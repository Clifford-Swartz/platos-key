"""
Official vLLM V1 Worker Extension for Rank-0 Multi-Depth Residual Stream Capture.
Captures exact token-aligned residual stream hidden states at specified decoder layers
(e.g., [14, 28, 42] of 48 on Inkling-2-Small) inside the SAME vLLM engine (no reload!),
fits top-r PCA on GPU, and writes a compact .npz archive directly from Rank 0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class PlatoHookExtension:
    """Mixed into vLLM Worker via worker_extension_cls='vllm_hook_ext.PlatoHookExtension'."""

    def _is_rank0(self) -> bool:
        rank = getattr(self, "rank", None)
        if rank is not None:
            return int(rank) == 0
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def plato_install_hooks(self, layer_indices: list[int]) -> dict:
        self._plato_rank0 = self._is_rank0()
        self._plato_layers = list(layer_indices)
        self._plato_active = False
        self._plato_cur_buf: dict[int, list[torch.Tensor]] = {l: [] for l in self._plato_layers}
        self._plato_saved_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in self._plato_layers}
        self._plato_offsets: list[list[int]] = []
        self._plato_hooks = []

        if not self._plato_rank0:
            return {"rank0": False}

        model = self.model_runner.model
        # Auto-discover the 48-layer (or largest >= 24) decoder ModuleList
        best_name = ""
        best_ml = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) >= 24:
                if "vision" in name.lower() or "visual" in name.lower():
                    continue
                if best_ml is None or len(mod) > len(best_ml):
                    best_ml = mod
                    best_name = name

        if best_ml is None:
            raise RuntimeError("Could not locate decoder nn.ModuleList inside vLLM model")

        for l_idx in self._plato_layers:
            def _make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self._plato_active:
                        return
                    # In vLLM decoder layers, output is typically (hidden_states, residual)
                    # where the full post-layer residual stream is hidden_states + residual!
                    if isinstance(out, tuple):
                        if len(out) >= 2 and isinstance(out[0], torch.Tensor) and isinstance(out[1], torch.Tensor) and out[0].shape == out[1].shape:
                            h = out[0] + out[1]
                        else:
                            h = out[0]
                    else:
                        h = out
                    if h.ndim == 3:
                        h = h.reshape(-1, h.shape[-1])
                    self._plato_cur_buf[idx].append(h.detach().to(torch.float16).cpu())
                return _hook

            self._plato_hooks.append(best_ml[l_idx].register_forward_hook(_make_hook(l_idx)))

        return {
            "rank0": True,
            "layers_path": best_name,
            "num_layers": len(best_ml),
            "hooked": self._plato_layers,
        }

    def plato_start_capture(self) -> bool:
        if self._plato_rank0:
            for l in self._plato_layers:
                self._plato_cur_buf[l].clear()
            self._plato_active = True
        return True

    def plato_finish_example(self, ex_idx: int, full_len: int, keep_tail: int) -> dict:
        if not self._plato_rank0:
            return {"rank0": False}
        self._plato_active = False

        lens = {}
        ok = True
        sliced: dict[int, torch.Tensor] = {}
        for l in self._plato_layers:
            parts = self._plato_cur_buf[l]
            if not parts:
                ok = False
                lens[l] = 0
                continue
            cat = torch.cat(parts, dim=0)
            lens[l] = int(cat.shape[0])
            # Take exact first full_len tokens (prefill), then slice last keep_tail (assistant completion)
            if cat.shape[0] < full_len:
                ok = False
                continue
            seq_h = cat[:full_len]
            sliced[l] = seq_h[full_len - keep_tail:full_len].contiguous()

        if ok:
            start_off = sum(c.shape[0] for c in self._plato_saved_chunks[self._plato_layers[0]])
            for l in self._plato_layers:
                self._plato_saved_chunks[l].append(sliced[l])
            self._plato_offsets.append([ex_idx, start_off, start_off + keep_tail])
            sample_norm = float(sliced[self._plato_layers[1]].float().norm(dim=-1).mean().item())
            has_nan = bool(torch.isnan(sliced[self._plato_layers[1]]).any().item())
            return {"rank0": True, "ok": True, "lens": lens, "keep_tail": keep_tail, "norm": round(sample_norm, 3), "has_nan": has_nan}
        return {"rank0": True, "ok": False, "lens": lens, "full_len": full_len, "keep_tail": keep_tail}

    def plato_save_pca(self, out_path: str, pca_dim: int = 256) -> dict:
        if not self._plato_rank0:
            return {"rank0": False}

        dev = torch.device("cuda:0")
        arrays: dict[str, np.ndarray] = {
            "offsets": np.array(self._plato_offsets, dtype=np.int64),
            "layers": np.array(self._plato_layers, dtype=np.int64),
        }
        stats: dict[str, dict] = {}
        for l in self._plato_layers:
            H_cpu = torch.cat(self._plato_saved_chunks[l], dim=0)  # [N_tok, d_T] fp16
            N, D = H_cpu.shape
            # Compute mean & covariance on GPU in float32 in chunks for zero OOM
            mu = torch.zeros(D, dtype=torch.float64, device=dev)
            chunk = 16384
            for s in range(0, N, chunk):
                x = H_cpu[s:s + chunk].to(dev, dtype=torch.float64)
                mu += x.sum(dim=0)
            mu = (mu / max(N, 1)).to(torch.float32)

            cov = torch.zeros((D, D), dtype=torch.float64, device=dev)
            for s in range(0, N, chunk):
                x = H_cpu[s:s + chunk].to(dev, dtype=torch.float32) - mu
                cov += (x.T @ x).to(torch.float64)
            cov /= max(N - 1, 1)

            evals, evecs = torch.linalg.eigh(cov)
            evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
            evecs = torch.flip(evecs, dims=[1])
            r = min(pca_dim, D)
            U = evecs[:, :r].to(torch.float32)  # [D, r]
            expl_var = float((evals[:r].sum() / evals.sum().clamp(min=1e-12)).item())

            # Project all N tokens into top-r PCA space (fp16)
            Z_parts = []
            for s in range(0, N, chunk):
                x = H_cpu[s:s + chunk].to(dev, dtype=torch.float32) - mu
                Z_parts.append((x @ U).to(torch.float16).cpu().numpy())
            Z = np.concatenate(Z_parts, axis=0)

            arrays[f"Z_l{l}"] = Z
            arrays[f"U_l{l}"] = U.cpu().numpy().astype(np.float32)
            arrays[f"mu_l{l}"] = mu.cpu().numpy().astype(np.float32)
            arrays[f"evals_l{l}"] = evals[:512].cpu().numpy().astype(np.float32)
            stats[f"layer_{l}"] = {
                "n_tokens": int(N),
                "d_teacher": int(D),
                "pca_dim": int(r),
                "explained_var_pct": round(100.0 * expl_var, 2),
                "top5_evals": [round(float(v), 3) for v in evals[:5].cpu().tolist()],
            }

        np.savez_compressed(out_path, **arrays)
        return {"rank0": True, "out_path": out_path, "n_examples": len(self._plato_offsets), "stats": stats}
