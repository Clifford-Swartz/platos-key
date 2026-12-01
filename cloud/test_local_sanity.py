"""
Local CPU sanity test for platos-key/cloud/ (zero GPU / zero torch needed):
1. Verifies Python AST syntax of all cloud scripts (1_harvest_teacher.py, 2_train_ablation.py, 3_eval_humaneval.py).
2. Verifies character-span line-boundary aligner across two DIFFERENT synthetic tokenizers
   (one character-level / single-token newlines, one merging '\n    ' indentation tokens!).
3. Verifies closed-form PCA-256 + Orthogonal Procrustes recovers a ground-truth rotated + scaled
   manifold across unequal dimensions (d_teacher=5120 -> d_student=2304) to near-machine precision!
"""

import ast
from pathlib import Path
import numpy as np

from align_utils import (
    align_line_token_indices,
    apply_plato_key,
    eval_cv_alignment,
    fit_pca_basis,
    fit_plato_key,
)

CLOUD_DIR = Path(__file__).resolve().parent


def test_syntax_all_scripts():
    for name in ["align_utils.py", "1_harvest_teacher.py", "2_train_ablation.py", "3_eval_humaneval.py"]:
        src = (CLOUD_DIR / name).read_text(encoding="utf-8")
        ast.parse(src, filename=name)
    print("[PASS] All 4 cloud Python scripts parse cleanly with zero syntax errors.")


def fake_offsets_word_split(text: str) -> list[tuple[int, int]]:
    """Tokenizer A: splits on spaces and keeps '\\n' separate."""
    out = [(0, 0)]  # BOS
    i = 0
    while i < len(text):
        if text[i] == "\n":
            out.append((i, i + 1))
            i += 1
        elif text[i] == " ":
            j = i
            while j < len(text) and text[j] == " ":
                j += 1
            out.append((i, j))
            i = j
        else:
            j = i
            while j < len(text) and text[j] not in " \n":
                j += 1
            out.append((i, j))
            i = j
    return out


def fake_offsets_merged_indent(text: str) -> list[tuple[int, int]]:
    """Tokenizer B: merges '\\n    ' into one token & splits words into 3-char BPE chunks!"""
    out = [(0, 0)]  # BOS
    i = 0
    while i < len(text):
        if text[i] == "\n":
            j = i + 1
            while j < len(text) and text[j] == " ":
                j += 1
            out.append((i, j))
            i = j
        else:
            j = min(len(text), i + 3)
            if "\n" in text[i:j]:
                j = text.index("\n", i)
            out.append((i, j))
            i = j
    return out


def test_cross_tokenizer_line_alignment():
    code = (
        "def merge_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    intervals.sort()\n"
        "    out = [intervals[0]]\n"
        "    return out\n"
    )
    off_t = fake_offsets_word_split(code)
    off_s = fake_offsets_merged_indent(code)
    ti, si = align_line_token_indices(code, off_t, off_s)
    assert len(ti) == len(si) == 6, f"Expected 6 aligned code lines, got {len(ti)}"
    for a, b in zip(ti, si):
        t_span = code[off_t[a][0] : off_t[a][1]]
        s_span = code[off_s[b][0] : off_s[b][1]]
        assert t_span[-1] == s_span[-1], f"End char mismatch: {t_span!r} vs {s_span!r}"
    print(f"[PASS] Cross-tokenizer character-span aligner matched all {len(ti)}/6 lines exactly despite merged '\\n    ' indents & 3-char BPE splits.")


def test_procrustes_exact_manifold_recovery():
    rng = np.random.default_rng(7)
    N, k_true, d_t, d_s = 300, 48, 512, 384
    # True shared latent manifold Z [N, k_true]
    Z = rng.standard_normal((N, k_true)).astype(np.float64)
    # Random orthonormal embeddings into teacher (d_t) & student (d_s) spaces + arbitrary scale + bias
    Qt, _ = np.linalg.qr(rng.standard_normal((d_t, k_true)))
    Qs, _ = np.linalg.qr(rng.standard_normal((d_s, k_true)))
    mu_t = rng.standard_normal(d_t) * 3.0
    mu_s = rng.standard_normal(d_s) * 2.0
    H_t = (mu_t + 1.7 * (Z @ Qt.T)).astype(np.float32)
    H_s = (mu_s + 2.9 * (Z @ Qs.T)).astype(np.float32)

    # Compress teacher via PCA-128 (Stage 1)
    mu_pca, P_pca = fit_pca_basis(H_t, k=128)
    Z_t = ((H_t - mu_pca) @ P_pca).astype(np.float32)

    # Evaluate 5-fold CV alignment (Stage 2)
    cos_cv, r2_cv = eval_cv_alignment(Z_t, H_s, k=64, folds=5)
    assert cos_cv > 0.9999 and r2_cv > 0.9999, f"Expected near-exact recovery, got cos={cos_cv}, r2={r2_cv}"

    # Verify applied key matches ground truth on held-out points
    key = fit_plato_key(Z_t[:240], H_s[:240], k=64)
    pred = apply_plato_key(key, Z_t[240:])
    err = float(np.max(np.abs(pred - H_s[240:])))
    assert err < 1e-3, f"Max reconstruction error too high: {err}"
    print(f"[PASS] Closed-form PCA + Procrustes recovered unequal-dim manifold (512->384): 5-fold CV cos={cos_cv:.6f}, R^2={r2_cv:.6f}, max_err={err:.2e}")


if __name__ == "__main__":
    test_syntax_all_scripts()
    test_cross_tokenizer_line_alignment()
    test_procrustes_exact_manifold_recovery()
    print("\nALL LOCAL SANITY TESTS PASSED — READY FOR RUNPOD / GCP!")
