"""
Universal vLLM V1 Rank-0 Multi-Depth Hidden State Extractor.
Directly wraps `layer.forward` (bypassing PyTorch register_forward_hook limitations under vLLM!)
and handles both `(hidden_states, residual)` tuple returns and plain tensor returns.
Requires `enforce_eager=True`, `enable_prefix_caching=False`, and `VLLM_USE_BREAKABLE_CUDAGRAPH=0`.
"""

from __future__ import annotations

import functools
import numpy as np
import torch
import torch.nn as nn


class UniversalPlatoHookExt:
    """Mixed into vLLM V1 Worker via worker_extension_cls='vllm_universal_hook.UniversalPlatoHookExt'."""

    def _is_rank0(self) -> bool:
        rank = getattr(self, "rank", None)
        if rank is not None:
            return int(rank) == 0
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def plato_inspect_model(self) -> dict:
        if not self._is_rank0():
            return {"rank0": False}
        model = self.model_runner.model
        mls = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList):
                mls.append((name, len(mod), type(mod[0]).__name__ if len(mod) else "empty"))
        return {
            "rank0": True,
            "model_cls": type(model).__name__,
            "model_module": type(model).__module__,
            "module_lists": mls,
        }

    def plato_install_wrappers(self, layer_indices: list[int]) -> dict:
        self._plato_rank0 = self._is_rank0()
        self._plato_layers = list(layer_indices)
        self._plato_active = False
        self._plato_cur_buf: dict[int, list[torch.Tensor]] = {l: [] for l in self._plato_layers}
        self._plato_saved_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in self._plato_layers}
        self._plato_offsets: list[list[int]] = []

        if not self._plato_rank0:
            return {"rank0": False}

        model = self.model_runner.model
        best_name = ""
        best_ml = None
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > max(self._plato_layers):
                if "vision" in name.lower() or "visual" in name.lower():
                    continue
                if best_ml is None or len(mod) > len(best_ml):
                    best_ml = mod
                    best_name = name

        if best_ml is None:
            raise RuntimeError(f"Could not locate decoder ModuleList with > {max(self._plato_layers)} layers")

        wrapped_info = []
        for l_idx in self._plato_layers:
            layer_mod = best_ml[l_idx]
            orig_forward = layer_mod.forward

            def _make_wrapped(idx: int, fn):
                @functools.wraps(fn)
                def _wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    if self._plato_active:
                        # vLLM decoder layers typically return (hidden_states, residual) where
                        # the true post-layer residual stream is hidden_states + residual!
                        if isinstance(out, tuple):
                            if (
                                len(out) >= 2
                                and isinstance(out[0], torch.Tensor)
                                and isinstance(out[1], torch.Tensor)
                                and out[0].shape == out[1].shape
                            ):
                                h = out[0] + out[1]
                            else:
                                h = out[0]
                        else:
                            h = out
                        if h.ndim == 3 and h.shape[1] == 4:
                            # 4-stream mHC residual [T, 4, D] -> pool streams to [T, D]
                            h = h.mean(dim=1)
                        elif h.ndim == 3:
                            h = h.reshape(-1, h.shape[-1])
                        self._plato_cur_buf[idx].append(h.detach().to(torch.float16).cpu())
                    return out
                return _wrapped

            layer_mod.forward = _make_wrapped(l_idx, orig_forward)
            wrapped_info.append((l_idx, type(layer_mod).__name__))

        return {
            "rank0": True,
            "layers_path": best_name,
            "num_layers": len(best_ml),
            "wrapped": wrapped_info,
        }

    def plato_start_capture(self) -> bool:
        if self._plato_rank0:
            for l in self._plato_layers:
                self._plato_cur_buf[l].clear()
            self._plato_active = True
        return True

    def plato_capture_last_tensor(self, layer_idx: int) -> list | None:
        """Debug helper for Gate A: return captured fp32 array as nested list for small seq."""
        if not self._plato_rank0:
            return None
        self._plato_active = False
        parts = self._plato_cur_buf.get(layer_idx, [])
        if not parts:
            return None
        return torch.cat(parts, dim=0).float().numpy().tolist()

    def plato_finish_anchors(self, ex_idx: int, full_len: int, anchor_tok_idxs: list[int]) -> dict:
        """
        Capture hidden states strictly at `anchor_tok_idxs` (within the first `full_len` prefill tokens)
        for all hooked layers. Keeps RAM tiny even for thousands of long coding examples!
        """
        if not self._plato_rank0:
            return {"rank0": False}
        self._plato_active = False

        lens = {}
        ok = True
        sliced: dict[int, torch.Tensor] = {}
        idx_t = torch.tensor(anchor_tok_idxs, dtype=torch.long)
        for l in self._plato_layers:
            parts = self._plato_cur_buf[l]
            if not parts:
                ok = False
                lens[l] = 0
                continue
            cat = torch.cat(parts, dim=0)
            lens[l] = int(cat.shape[0])
            if cat.shape[0] < full_len or max(anchor_tok_idxs) >= full_len:
                ok = False
                continue
            seq_h = cat[:full_len]
            sliced[l] = seq_h[idx_t].contiguous()

        if ok:
            start_off = sum(c.shape[0] for c in self._plato_saved_chunks[self._plato_layers[0]])
            n_a = len(anchor_tok_idxs)
            for l in self._plato_layers:
                self._plato_saved_chunks[l].append(sliced[l])
            self._plato_offsets.append([ex_idx, start_off, start_off + n_a])
            mid_l = self._plato_layers[len(self._plato_layers) // 2]
            sample_norm = float(sliced[mid_l].float().norm(dim=-1).mean().item())
            has_nan = bool(torch.isnan(sliced[mid_l]).any().item())
            return {"rank0": True, "ok": True, "lens": lens, "n_anchors": n_a, "norm": round(sample_norm, 3), "has_nan": has_nan}
        return {"rank0": True, "ok": False, "lens": lens, "full_len": full_len}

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
            H_cpu = torch.cat(self._plato_saved_chunks[l], dim=0)
            N, D = H_cpu.shape
            H = H_cpu.to(dev, dtype=torch.float32)
            mu = H.mean(dim=0, keepdim=True)
            Hc = H - mu
            cov = (Hc.T @ Hc) / max(N - 1, 1)
            evals, evecs = torch.linalg.eigh(cov.double())
            evals = torch.flip(evals, dims=[0]).clamp(min=0.0)
            evecs = torch.flip(evecs, dims=[1])
            r = min(pca_dim, D, N - 1)
            U = evecs[:, :r].float()
            Z = (Hc @ U).to(torch.float16).cpu().numpy()
            expl = float((evals[:r].sum() / evals.sum().clamp(min=1e-12)).item())
            arrays[f"Z_l{l}"] = Z
            arrays[f"U_l{l}"] = U.cpu().numpy().astype(np.float32)
            arrays[f"mu_l{l}"] = mu.squeeze(0).cpu().numpy().astype(np.float32)
            arrays[f"evals_l{l}"] = evals[:512].cpu().numpy().astype(np.float32)
            stats[f"layer_{l}"] = {
                "n_anchors": int(N), "d_teacher": int(D), "pca_dim": int(r),
                "explained_var_pct": round(100.0 * expl, 2),
            }
        np.savez_compressed(out_path, **arrays)
        return {"rank0": True, "out_path": out_path, "n_examples": len(self._plato_offsets), "stats": stats}
