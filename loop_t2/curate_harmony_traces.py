#!/usr/bin/env python3
"""
Decontaminated Harmony Reasoning Trace Curator (`curate_harmony_traces.py`)
===========================================================================
Builds the 516-row (`480` train + `36` val) native Muse-Glimmer-1.5 Harmony trace corpus
for `Phase-Gated T=2 + LoopCD` training, enforcing:
  1. Exact Muse-Glimmer-1.5 Harmony tokenization (`<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`)
     with zero-false-positive 4-state `in_think` token mask (`<|start|> -> assistant -> ' to' -> '=self'` enters,
     any control boundary `>= 200000` exits).
  2. Strict decontamination against ALL 18 tasks in `shootout_suite.py` AND ALL 16 tasks in
     `bench_glimmer15_vs_plato_v5.py` + `eval_glimmer15_plato_shootout.py`:
       - Zero exact benchmark function/class/struct identifier hits
       - Zero normalized 8-word n-gram overlaps with any benchmark prompt!
  3. Balanced multi-domain + on-policy Glimmer-1.5 GRPO winning rollout composition (`<= 2048` tokens,
     complete `<|eot|>` ending, non-empty `to=self` reasoning span AND non-empty `to=user` / tool span).
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

sys.path.insert(0, "/vault/Projects/AI Infrastructure/model Bridge/platos-key/cloud")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5/loop_exp")

import glimmer15_plato_common as G  # noqa: E402
import bench_glimmer15_vs_plato_v5 as B_LEGACY  # noqa: E402
import eval_glimmer15_plato_shootout as E_LEGACY  # noqa: E402
import shootout_suite as S18  # noqa: E402

SNAP_TOK = Path("/home/blackmamba/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
DATA_V2 = Path("/vault/Projects/AI Infrastructure/model Bridge/platos-key/cloud/data/glimmer15_plato_v2")
OUT_DIR = Path("/vault/models/muse-glimmer-1.5/loop_exp/data")

# Exact Muse-Glimmer-1.5 Harmony Token IDs
TID_START = 200022      # <|start|>
TID_ASSISTANT = 140680  # assistant
TID_SPACE_TO = 328      # ' to'
TID_EQ_SELF = 19669     # '=self'
TID_EOM = 200007        # <|eom|>
TID_EOT = 200008        # <|eot|>
TID_BOS = 200000        # <|begin_of_text|>
TID_EOS = 200001        # <|end_of_text|>


def compute_harmony_think_mask(token_ids: list[int]) -> list[int]:
    """
    Exact 4-state Harmony `to=self` phase mask (`1` when predicting private reasoning tokens, `0` otherwise).
    Zero false positives on code containing `=self` because `<|start|>` (200022) is a protected control token.
    """
    hdr = 0
    in_think = 0
    mask: list[int] = []
    for tid in token_ids:
        if tid == TID_START:
            in_think = 0
            hdr = 1
        elif tid in (TID_BOS, TID_EOS, TID_EOM, TID_EOT):
            in_think = 0
            hdr = 0
        elif hdr == 1:
            hdr = 2 if tid == TID_ASSISTANT else 0
        elif hdr == 2:
            hdr = 3 if tid == TID_SPACE_TO else 0
        elif hdr == 3:
            if tid == TID_EQ_SELF:
                in_think = 1
            hdr = 0
        mask.append(in_think)
    return mask


def words_8grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def build_forbidden_sets() -> tuple[set[str], set[tuple[str, ...]], list[str]]:
    banned_ids: set[str] = set()
    banned_8grams: set[tuple[str, ...]] = set()
    bench_names: list[str] = []

    for t in S18.TASKS:
        bench_names.append(f"loop18:{t['id']}")
        for kw in t["keywords"]:
            banned_ids.add(kw.lower())
        banned_8grams |= words_8grams(t["prompt"])

    for t in B_LEGACY.TASKS:
        bench_names.append(f"legacy6:{t['id']}")
        banned_8grams |= words_8grams(t["prompt"])

    for t in E_LEGACY.ALGO_TASKS:
        bench_names.append(f"legacy10:{t['id']}")
        banned_8grams |= words_8grams(t["prompt"])

    # Explicit legacy identifiers
    for kw in [
        "cobs_encode", "cobs_decode", "shortest_path_max_edges", "osa_distance",
        "max_walk_value", "rangebit", "min_hamiltonian_path", "sliding_medians",
        "max_interval_weight", "lex_toposort", "search_mcu_parts", "check_pinmux_conflict",
    ]:
        banned_ids.add(kw)

    return banned_ids, banned_8grams, bench_names


def is_contaminated(text: str, banned_ids: set[str], banned_8grams: set[tuple[str, ...]]) -> str | None:
    low = text.lower()
    for bid in banned_ids:
        if bid in low:
            return f"id:{bid}"
    ng = words_8grams(low)
    hit = ng & banned_8grams
    if hit:
        return f"8gram:{' '.join(next(iter(hit)))}"
    return None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(SNAP_TOK), local_files_only=True)
    tok.chat_template = (SNAP_TOK / "chat_template.jinja").read_text(encoding="utf-8")

    # Sanity-check our 4-state Harmony automaton on a synthetic multi-turn + `x=self` Python snippet
    test_str = (
        "<|begin_of_text|><|start|>user<|message|>Write x=self.<|eot|>"
        "<|start|>assistant to=self<|message|>Thinking about x=self here.<|eom|>"
        "<|start|>assistant to=user<|message|>def f(self): x=self; return x<|eot|>"
    )
    t_ids = tok.encode(test_str, add_special_tokens=False)
    t_mask = compute_harmony_think_mask(t_ids)
    think_decoded = tok.decode([tid for tid, m in zip(t_ids, t_mask) if m == 1])
    non_think_decoded = tok.decode([tid for tid, m in zip(t_ids, t_mask) if m == 0])
    assert "=self<|message|>Thinking about x=self here." == think_decoded, f"Bad think span: {think_decoded!r}"
    assert "def f(self): x=self; return x" in non_think_decoded

    banned_ids, banned_8grams, bench_names = build_forbidden_sets()
    print(f"Decontamination guards armed: {len(bench_names)} benchmark tasks | {len(banned_ids)} banned identifiers | {len(banned_8grams)} banned 8-grams", flush=True)

    max_len = 2048
    candidates_by_track: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_hashes: set[str] = set()
    n_contam = 0
    contam_reasons: list[str] = []

    # 1. Harvest complete, positive-advantage ON-POLICY Glimmer-1.5 GRPO rollouts first!
    for fn in ("grpo_r2_active_rollouts.jsonl", "grpo_r1_active_rollouts.jsonl"):
        p = DATA_V2 / fn
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                if float(row.get("advantage", 0.0)) <= 0.05:
                    continue
                fids = row.get("full_ids") or []
                cstart = int(row.get("comp_start", 0))
                if not (64 <= len(fids) <= max_len) or fids[-1] != TID_EOT or cstart <= 8:
                    continue
                decoded = tok.decode(fids)
                reason = is_contaminated(decoded, banned_ids, banned_8grams)
                if reason:
                    n_contam += 1
                    contam_reasons.append(f"{fn}:{idx}:{reason}")
                    continue
                h = hashlib.sha256(decoded[:500].encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                tmask = compute_harmony_think_mask(fids)
                n_think = sum(tmask[cstart:])
                n_final = (len(fids) - cstart) - n_think
                if n_think < 32 or n_final < 16:
                    continue
                seen_hashes.add(h)
                labels = [-100] * cstart + fids[cstart:]
                candidates_by_track["onpolicy_grpo_lcb"].append({
                    "id": f"grpo_{fn[:7]}_{idx:04d}",
                    "track": "onpolicy_grpo_lcb",
                    "input_ids": fids,
                    "labels": labels,
                    "think_mask": tmask,
                    "comp_start": cstart,
                    "n_tokens": len(fids),
                    "n_think_tokens": n_think,
                    "n_final_tokens": n_final,
                })

    # 2. Harvest balanced multi-domain Harmony traces from `glimmer15_v2_train_mix.jsonl`
    mix_p = DATA_V2 / "glimmer15_v2_train_mix.jsonl"
    with mix_p.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            raw = json.loads(line)
            raw_txt = json.dumps(raw.get("messages", [])) + "\n" + str(raw.get("completion_text", ""))
            reason = is_contaminated(raw_txt, banned_ids, banned_8grams)
            if reason:
                n_contam += 1
                contam_reasons.append(f"v2mix:{idx}:{reason}")
                continue
            enc = G.encode_glimmer15_harmony_example(tok, raw, max_seq_len=max_len)
            if enc is None:
                continue
            fids = enc["input_ids"]
            cstart = int(enc["asst_start"])
            if fids[-1] != TID_EOT:
                continue
            h = hashlib.sha256(tok.decode(fids[:min(len(fids), cstart + 64)]).encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            tmask = compute_harmony_think_mask(fids)
            n_think = sum(tmask[cstart:])
            n_final = (len(fids) - cstart) - n_think
            if n_think < 32 or n_final < 16:
                continue
            seen_hashes.add(h)
            trk = str(raw.get("track", "general"))
            candidates_by_track[trk].append({
                "id": f"v2_{trk}_{idx:04d}",
                "track": trk,
                "input_ids": fids,
                "labels": enc["labels"],
                "think_mask": tmask,
                "comp_start": cstart,
                "n_tokens": len(fids),
                "n_think_tokens": n_think,
                "n_final_tokens": n_final,
            })

    print("Available clean candidates by track:", {k: len(v) for k, v in candidates_by_track.items()}, flush=True)
    print(f"Filtered out {n_contam} potentially overlapping rows: {contam_reasons[:8]}", flush=True)

    rng = random.Random(20261224)
    for k in candidates_by_track:
        rng.shuffle(candidates_by_track[k])

    # Stratified selection: 516 rows total (480 train + 36 val), prioritizing coding, embedded/EE, algorithms, math, and tool use
    quotas = {
        "onpolicy_grpo_lcb": 90,
        "ergo_1_1T_coding": 120,
        "software_bigcodebench_hard": 90,
        "competitive_lcb_v6": 76,
        "stem_math_reasoning": 70,
        "ee_verilog": 50,
        "tool_use_bfcl": 20,
    }
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for trk, q in quotas.items():
        pool = candidates_by_track.get(trk, [])
        selected.extend(pool[:q])
        leftovers.extend(pool[q:])
    for trk, pool in candidates_by_track.items():
        if trk not in quotas:
            leftovers.extend(pool)
    rng.shuffle(leftovers)
    target_total = 516
    if len(selected) < target_total:
        selected.extend(leftovers[: target_total - len(selected)])
    selected = selected[:target_total]
    rng.shuffle(selected)

    val_rows = selected[:36]
    train_rows = selected[36:]

    train_p = OUT_DIR / "harmony_loop_train.jsonl"
    val_p = OUT_DIR / "harmony_loop_val.jsonl"
    with train_p.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with val_p.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    def sha256_p(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    receipt = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "max_seq_len": max_len,
        "mean_tokens_train": round(sum(r["n_tokens"] for r in train_rows) / len(train_rows), 1),
        "mean_think_tokens_train": round(sum(r["n_think_tokens"] for r in train_rows) / len(train_rows), 1),
        "mean_final_tokens_train": round(sum(r["n_final_tokens"] for r in train_rows) / len(train_rows), 1),
        "track_breakdown_train": dict(collections.Counter(r["track"] for r in train_rows)),
        "track_breakdown_val": dict(collections.Counter(r["track"] for r in val_rows)),
        "decontaminated_against_benchmarks": len(bench_names),
        "banned_identifier_count": len(banned_ids),
        "banned_8gram_count": len(banned_8grams),
        "contaminated_rows_rejected": n_contam,
        "contaminated_examples": contam_reasons[:15],
        "train_sha256": sha256_p(train_p),
        "val_sha256": sha256_p(val_p),
    }
    rec_p = OUT_DIR / "decontamination_receipt.json"
    rec_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
