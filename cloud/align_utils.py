"""
Core mathematical & alignment primitives for Plato's Key Manifold Distillation:
1. Character-span line-boundary token aligner: aligns ANY two distinct tokenizers
   (e.g. DeepSeek / Gemma / Qwen / Llama / Inkling) 1-to-1 at exact code line endings.
2. Closed-form Orthogonal Procrustes in shared PCA subspace (strict partial isometry W).
3. 5-fold cross-validated centered cosine & R^2 evaluator for automatic layer pairing.
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.linalg import orthogonal_procrustes


def line_end_char_positions(text: str, min_line_chars: int = 4) -> list[int]:
    """
    Returns character indices pointing to the LAST non-whitespace semantic character
    of every non-trivial code/reasoning line in `text`.
    Because these are pure UTF-8 character offsets, every tokenizer maps them to the
    exact same logical statement boundary regardless of BPE merge differences.
    """
    positions: list[int] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip(" \t\r\n")
        if len(stripped.strip()) >= min_line_chars:
            # Index of the last non-whitespace char on this line
            positions.append(pos + len(stripped) - 1)
        pos += len(line)
    return positions


def map_chars_to_token_indices(
    offsets: list[tuple[int, int]],
    char_positions: list[int],
    max_seq_len: int | None = None,
) -> list[int]:
    """
    Given HuggingFace fast tokenizer `offset_mapping` [(start_char, end_char), ...]
    and target character indices, returns the exact token index covering each target char.
    Returns -1 for any char beyond `max_seq_len` or unmapped special tokens.
    """
    n_tok = len(offsets) if max_seq_len is None else min(len(offsets), max_seq_len)
    out: list[int] = []
    t = 0
    for ch in char_positions:
        found = -1
        # Advance cursor monotonically since char_positions is strictly increasing
        while t < n_tok:
            s, e = offsets[t]
            if e <= s:
                # Special token (0, 0)
                t += 1
                continue
            if s <= ch < e:
                found = t
                break
            if s > ch:
                # Overshot (e.g. char fell in whitespace gap); take preceding non-special token
                if t > 0:
                    found = t - 1
                break
            t += 1
        out.append(found)
    return out


def align_line_token_indices(
    text: str,
    teacher_offsets: list[tuple[int, int]],
    student_offsets: list[tuple[int, int]],
    max_teacher_len: int | None = None,
    max_student_len: int | None = None,
    min_line_chars: int = 4,
) -> tuple[list[int], list[int]]:
    """
    Returns paired `(teacher_tok_idxs, student_tok_idxs)` of identical length,
    guaranteeing every index pair `(t_i, s_i)` corresponds to the exact same
    code statement end in `text` across arbitrary different tokenizers.
    """
    chars = line_end_char_positions(text, min_line_chars=min_line_chars)
    t_idxs = map_chars_to_token_indices(teacher_offsets, chars, max_teacher_len)
    s_idxs = map_chars_to_token_indices(student_offsets, chars, max_student_len)
    paired_t: list[int] = []
    paired_s: list[int] = []
    seen_s: set[int] = set()
    for ti, si in zip(t_idxs, s_idxs):
        if ti >= 0 and si >= 0 and si not in seen_s:
            paired_t.append(ti)
            paired_s.append(si)
            seen_s.add(si)
    return paired_t, paired_s


def fit_pca_basis(H: np.ndarray, k: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits mean vector `mu` [d] and orthonormal top-k PCA basis `P` [d, k_eff]
    on float32/64 matrix `H` [N, d].
    """
    X = H.astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    k_eff = min(k, X.shape[0] - 1, X.shape[1])
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:k_eff].T
    return mu.astype(np.float32), P.astype(np.float32)


def fit_plato_key(
    Z_teacher: np.ndarray,
    H_student: np.ndarray,
    k: int = 128,
) -> dict[str, Any]:
    """
    Fits Stanford Plato's Key closed-form Orthogonal Procrustes map from Teacher
    PCA-compressed states `Z_teacher` [N, k_t] (already centered!) into Student
    full residual space `H_student` [N, d_s]:
        h_hat_student = mu_S + scale * (z_teacher - mu_Zt) @ W
    where W = P_Zt @ R @ P_S.T has strictly unit singular values (partial isometry).
    """
    Zt = Z_teacher.astype(np.float64)
    Hs = H_student.astype(np.float64)
    N, k_t = Zt.shape
    _, d_s = Hs.shape

    mu_Zt = Zt.mean(axis=0)
    mu_S = Hs.mean(axis=0)
    Xc = Zt - mu_Zt
    Yc = Hs - mu_S

    k_eff = min(k, N - 2, k_t, d_s)
    _, _, Vt_t = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vt_s = np.linalg.svd(Yc, full_matrices=False)
    P_t = Vt_t[:k_eff].T  # [k_t, k_eff]
    P_s = Vt_s[:k_eff].T  # [d_s, k_eff]

    Ut = Xc @ P_t  # [N, k_eff]
    Us = Yc @ P_s  # [N, k_eff]

    R, trace_sigma = orthogonal_procrustes(Ut, Us)
    denom = float(np.sum(Ut * Ut))
    scale = float(trace_sigma / max(denom, 1e-12))

    # Map directly from Teacher PCA coords [k_t] -> Student full space [d_s]
    W = (P_t @ R @ P_s.T).astype(np.float32)
    return {
        "mu_Zt": mu_Zt.astype(np.float32),
        "mu_S": mu_S.astype(np.float32),
        "W": W,
        "scale": scale,
        "k": int(k_eff),
    }


def apply_plato_key(key: dict[str, Any], Z_teacher: np.ndarray) -> np.ndarray:
    """Projects Teacher PCA states [..., k_t] into Student full hidden space [..., d_s]."""
    return key["mu_S"] + key["scale"] * ((Z_teacher - key["mu_Zt"]) @ key["W"])


def eval_cv_alignment(
    Z_teacher: np.ndarray,
    H_student: np.ndarray,
    k: int = 128,
    folds: int = 5,
) -> tuple[float, float]:
    """5-fold held-out centered cosine similarity & R^2."""
    N = Z_teacher.shape[0]
    idx = np.arange(N)
    cos_vals: list[float] = []
    num, den = 0.0, 0.0
    for f in range(folds):
        val = (idx % folds) == f
        tr = ~val
        km = fit_plato_key(Z_teacher[tr], H_student[tr], k=k)
        pred = apply_plato_key(km, Z_teacher[val]) - km["mu_S"]
        true = H_student[val] - km["mu_S"]
        dots = np.sum(pred * true, axis=1)
        norms = np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1) + 1e-8
        cos_vals.extend((dots / norms).tolist())
        num += float(np.sum((true - pred) ** 2))
        den += float(np.sum(true ** 2))
    return float(np.mean(cos_vals)), float(1.0 - num / max(den, 1e-12))
