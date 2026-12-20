"""
vLLM Worker Extension for TRUE 1.1T Amazon-FMR/Ergo 3-Depth [L20, L42, L58] (d=8192)
Hidden-State Capture on Rank 0 (Zero Model Reload!).

Loaded into vLLM via `worker_extension_cls="ergo_hook_ext.ErgoHookExtension"` with
`enforce_eager=True`, `enable_chunked_prefill=False`, `enable_prefix_caching=False`.
Because vLLM TP all-reduces the residual stream after each decoder layer, Rank 0 holds
the complete replicated [seq_len, 8192] hidden state at every layer!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _find_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    best_name, best_ml = "", None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 48:
            if best_ml is None or len(mod) > len(best_ml):
                best_name, best_ml = name, mod
    if best_ml is None:
        raise RuntimeError(f"Could not find >=48-layer ModuleList in {type(model).__name__}")
    return best_name, best_ml


class ErgoHookExtension:
    """Injected into every vLLM worker; captures strictly on TP Rank 0."""

    def ergo_init_hooks(self, layer_indices: list[int], dump_dir: str) -> dict[str, Any]:
        rank = int(getattr(self, "rank", os.environ.get("RANK", 0)))
        self._ergo_rank = rank
        self._ergo_enabled = False
        self._ergo_layers = list(layer_indices)
        self._ergo_dump_dir = Path(dump_dir)
        self._ergo_dump_dir.mkdir(parents=True, exist_ok=True)
        self._ergo_buf: dict[int, list[torch.Tensor]] = {l: [] for l in self._ergo_layers}
        self._ergo_hooks = []

        if rank != 0:
            return {"rank": rank, "attached": False}

        model = self.model_runner.model
        ml_name, layers = _find_decoder_layers(model)
        n_layers = len(layers)
        for li in self._ergo_layers:
            if li >= n_layers:
                raise ValueError(f"Layer {li} >= {n_layers}")

            def _make_hook(layer_id: int):
                def _fn(_mod, _inp, out):
                    if not self._ergo_enabled:
                        return
                    if isinstance(out, tuple):
                        h = out[0]
                        res = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
                        if res is not None and res.shape == h.shape:
                            vec = (h.float() + res.float()).to(torch.float16)
                        else:
                            vec = h.to(torch.float16)
                    else:
                        vec = out.to(torch.float16)
                    # Flatten [B, S, D] -> [N, D] if 3D; vLLM eager is usually 2D [N, D]
                    if vec.ndim == 3:
                        vec = vec.reshape(-1, vec.shape[-1])
                    self._ergo_buf[layer_id].append(vec.detach().cpu())
                return _fn

            self._ergo_hooks.append(layers[li].register_forward_hook(_make_hook(li)))

        return {
            "rank": rank,
            "attached": True,
            "model_cls": type(model).__name__,
            "layers_attr": ml_name,
            "num_layers": n_layers,
            "hooked_layers": self._ergo_layers,
        }

    def ergo_set_enabled(self, enabled: bool) -> bool:
        if getattr(self, "_ergo_rank", -1) == 0:
            self._ergo_enabled = bool(enabled)
            for l in self._ergo_layers:
                self._ergo_buf[l].clear()
        return bool(enabled)

    def ergo_pop_anchors(self, save_tag: str, tok_indices: list[int], expected_seq_len: int) -> dict[str, Any]:
        """
        On Rank 0, concatenate captured prefill chunks, verify length >= expected_seq_len,
        slice ONLY the requested semantic-boundary tok_indices, and save compact fp16 .pt
        to dump_dir/{save_tag}.pt (zero IPC pickle overhead!).
        """
        if getattr(self, "_ergo_rank", -1) != 0:
            return {"rank": getattr(self, "_ergo_rank", -1), "saved": False}

        info: dict[str, Any] = {"rank": 0, "saved": False, "shapes": {}}
        out_tensors: dict[str, torch.Tensor] = {}
        for l in self._ergo_layers:
            chunks = self._ergo_buf[l]
            self._ergo_buf[l] = []
            if not chunks:
                info["error"] = f"Empty buffer at layer {l}"
                return info
            # Prefer the prefill pass (first chunk with rows >= expected_seq_len, or cat of chunks)
            cat = chunks[0] if chunks[0].shape[0] >= expected_seq_len else torch.cat(chunks, dim=0)
            info["shapes"][str(l)] = list(cat.shape)
            if cat.shape[0] < expected_seq_len:
                info["error"] = f"Short capture at L{l}: got {cat.shape[0]} < expected {expected_seq_len}"
                return info
            # Take strictly the first expected_seq_len rows (prefill tokens)
            seq_h = cat[:expected_seq_len]
            idx_t = torch.tensor(tok_indices, dtype=torch.long)
            sliced = seq_h[idx_t].contiguous()
            if not torch.isfinite(sliced).all():
                info["error"] = f"Non-finite values at L{l}"
                return info
            out_tensors[f"L{l}"] = sliced

        out_path = self._ergo_dump_dir / f"{save_tag}.pt"
        torch.save(out_tensors, str(out_path))
        info["saved"] = True
        info["path"] = str(out_path)
        info["n_anchors"] = len(tok_indices)
        info["d_model"] = int(out_tensors[f"L{self._ergo_layers[0]}"].shape[-1])
        return info
