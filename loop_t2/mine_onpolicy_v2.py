#!/usr/bin/env python3
"""
100% On-Policy Long-Horizon (`<= 3840` tok, SWA-Crossing) Harmony Trace Miner (`mine_onpolicy_v2.py`)
=====================================================================================================
Eliminates the V1 off-policy teacher CoT checklist drift & `<= 2048` SWA-horizon blind spot by building
a 100% authentic `Muse-Glimmer-1.5-30B-Plato-v2-Heretic` on-policy dataset (`0%` off-policy teacher rows):
  1. Harvests unique-prompt, verified positive-advantage (`adv > 0.10`), decontaminated on-policy
     Glimmer-1.5 / Plato-v2 GRPO rollouts up to `3840` tokens (explicitly crossing `SWA_WINDOW = 2048`).
  2. Mines ~136 fresh, complete (`finish_reason == "stop"`), loop-free (`< 3` 10-gram repeats)
     on-policy `Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K` completions via `glimmer_inproc_eval`
     (`DFlash-2` 16-tok speculative decoding, `effort="medium"`, `max_tokens=3200`) across disjoint
     C99 systems/DSP/protocol tasks, hard algorithms, EE/Verilog, and STEM math derivations.
  3. Verifies zero overlap against all 34 evaluation benchmark tasks (`banned_ids` + `banned_8grams`).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/vault/Projects/AI Infrastructure/model Bridge/platos-key/cloud")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5")
sys.path.insert(0, "/vault/models/muse-glimmer-1.5/loop_exp")

from transformers import AutoTokenizer  # noqa: E402
import glimmer15_plato_common as G  # noqa: E402
import curate_harmony_traces as C  # noqa: E402
import eval_glimmer15_loop_shootout as E_RUN  # noqa: E402

WORK_DIR = Path("/vault/models/muse-glimmer-1.5/loop_exp")
OUT_DIR = WORK_DIR / "data_v2"
DATA_ROOT = Path("/vault/Projects/AI Infrastructure/model Bridge/platos-key/cloud/data")
INT4_GGUF = Path("/vault/models/muse-glimmer-1.5/gguf/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-INT4-Q4_K.gguf")

MAX_SEQ_LEN = 3840

# 24 clean, 100% disjoint C99 embedded / DSP / protocol / data-structure prompts
DISJOINT_C99_SYSTEMS_PROMPTS: list[str] = [
    "Write a self-contained C99 implementation of an unsigned and signed LEB128 varint encoder and decoder (`size_t uleb128_enc(uint64_t v, uint8_t *out, size_t cap)`, `int uleb128_dec(const uint8_t *in, size_t len, uint64_t *v, size_t *consumed)`, and signed `sleb128_enc`/`sleb128_dec` with proper sign-extension and overflow rejection beyond 64 bits). Return a single ```c code block.",
    "Implement a lock-free single-producer single-consumer byte ring buffer in C99 (`spsc_ring_t` with power-of-two capacity up to 4096) supporting wrap-around scatter/gather `spsc_peek_iov` (returning up to 2 spans), `spsc_write`, and `spsc_consume` without modulo division. Return a single ```c code block.",
    "Write a C99 XMODEM-128 packet receiver state machine (`xmodem_rx_feed`) validating SOH (0x01), block number, bitwise-complement block number (`blk ^ inv_blk == 0xFF`), 128-byte payload, and big-endian CRC-16/XMODEM (poly `0x1021`, init `0x0000`), handling duplicate block re-ACK vs sequence error NACK. Return a single ```c code block.",
    "Implement a 16-iteration fixed-point Q2.30 circular-mode CORDIC `cordic_sincos_q30(int32_t theta_q30, int32_t *sin_out, int32_t *cos_out)` in C99 handling all four quadrants `[-pi, pi]` via quadrant folding without 32-bit signed overflow. Return a single ```c code block.",
    "Write a C99 strict RFC-3629 UTF-8 streaming byte decoder (`utf8_step(uint32_t *state, uint32_t *codepoint, uint8_t byte)`) that rejects overlong encodings, UTF-16 surrogates (`U+D800..U+DFFF`), and codepoints above `U+10FFFF`. Return a single ```c code block.",
    "Implement a C99 fixed-point Q16.16 discrete PID controller (`pid_q16_step`) with derivative-on-measurement, programmable integral clamping (anti-windup), and saturating 32-bit Q16.16 output clamping using 64-bit intermediate products. Return a single ```c code block.",
    "Write a C99 scatter-gather DMA descriptor chain validator (`dma_validate_chain`) over an array of 64 descriptors: detect cycles (Floyd tortoise-hare), unaligned 4-byte source/dest addresses, zero-length transfers, and total byte count overflow past `max_total_bytes`. Return a single ```c code block.",
    "Implement an intrusive 4-level hierarchical timing wheel (`twheel_t`, 4 wheels of 64 slots each, 24-bit tick horizon) in C99 supporting `twheel_schedule`, `twheel_cancel`, and `twheel_advance` cascading higher-wheel timers down cleanly on wrap. Return a single ```c code block.",
    "Write a C99 64-bit SipHash-2-4 MAC function (`uint64_t siphash24(const void *src, size_t len, const uint8_t key[16])`) strictly handling unaligned little-endian 64-bit loads, tail length byte packing, and 2 compression / 4 finalization rounds. Return a single ```c code block.",
    "Implement a C99 SLIP (RFC 1055) frame encoder and streaming frame decoder (`slip_encode`, `slip_decode_byte`) handling END (`0xC0`), ESC (`0xDB`), ESC_END (`0xDC`), ESC_ESC (`0xDD`), invalid escape sequences, and receive buffer overflow recovery. Return a single ```c code block.",
    "Write a C99 IEEE-754 binary16 (FP16) to binary32 (FP32) and binary32 to binary16 converter (`fp16_to_fp32_bits`, `fp32_to_fp16_rne_bits`) using pure integer bit manipulation with exact round-to-nearest-even on subnormals, normals, infinities, and NaN payload preservation. Return a single ```c code block.",
    "Implement a C99 static-pool min-max binary heap (`minmax_heap_t`, capacity 256 `int32_t` keys) supporting `O(log n)` `push`, `pop_min`, `pop_max`, and `O(1)` `peek_min` / `peek_max`. Return a single ```c code block.",
    "Write a C99 UART 16x oversampling software receiver (`uart_oversample_tick`) tracking start-bit falling edge validation at tick 8, 8N1 data sampling at ticks 24..136, even-parity optional check, and framing error detection on stop bit. Return a single ```c code block.",
    "Implement a C99 `lz77_tiny_compress` and `lz77_tiny_decompress` over a 256-byte sliding history window using literal tokens and `(offset, length)` backreferences (`length` 3..18), verifying exact round-trip bounds checking on corrupted inputs. Return a single ```c code block.",
    "Write a C99 32-bit bit-reversal-permutation radix-2 in-place integer NTT (`ntt_inplace`, prime `MOD = 998244353`, primitive root `3`) and inverse `intt_inplace` for power-of-two lengths up to 1024. Return a single ```c code block.",
    "Implement a C99 SPI flash sector-erase / page-program address splitter (`spi_flash_plan_write`) that splits an arbitrary `[addr, addr + len)` write across 256-byte page boundaries while identifying which 4096-byte sectors require read-modify-erase-write because existing flash bytes cannot transition `0 -> 1`. Return a single ```c code block.",
    "Write a C99 deterministic priority-inheritance mutex simulator (`pi_mutex_sim`) for up to 16 RTOS tasks and 8 mutexes supporting transitive priority boosting across chained lock holders and exact base/effective priority restoration on unlock. Return a single ```c code block.",
    "Implement a C99 polyphase 3:2 rational sample-rate converter (`resample_3_to_2_q15`) using a 24-tap Q1.15 FIR filter bank (`8` taps per phase) with 64-bit accumulation and symmetric Q1.15 saturation. Return a single ```c code block.",
    "Write a C99 CBOR (RFC 8949 subset) deterministic encoder and parser for unsigned/negative integers, byte strings, arrays, and integer-keyed maps with strict bounds checking and canonical key-order verification. Return a single ```c code block.",
    "Implement a C99 Hamming(72,64) SECDED ECC encoder and syndrome decoder (`secded64_encode`, `secded64_decode`) that corrects any single-bit error in the 64-bit data or 8-bit parity and detects any double-bit error. Return a single ```c code block.",
    "Write a C99 NMEA-0183 `$GPGGA` sentence tokenizer and fixed-point parser (`parse_gpgga`) validating `*HH` XOR checksum, empty comma-separated fields, `ddmm.mmmm` latitude/longitude conversion to microdegrees (`int32_t`), fix quality, and altitude millimeters. Return a single ```c code block.",
    "Implement a C99 bounded B-tree of minimum degree `t = 2` (2-3-4 tree) in a static node array (`64` nodes, no `malloc`) supporting integer key `insert`, `contains`, and sorted traversal. Return a single ```c code block.",
    "Write a C99 Modbus RTU slave PDU handler (`modbus_rtu_handle`) validating little-endian CRC-16/MODBUS (poly `0xA001` reflected, init `0xFFFF`), function codes `0x03` (Read Holding Registers), `0x06` (Write Single), and `0x10` (Write Multiple), and exception responses `0x01/0x02/0x03`. Return a single ```c code block.",
    "Implement a C99 phase-accumulating fractional-N clock divider & first-order sigma-delta modulator (`frac_div_step`) producing jitter-bounded integer divide ratios `N` or `N+1` whose exact rational average equals `N + num/den`. Return a single ```c code block.",
]


def has_excessive_ngram_repeat(text: str, n: int = 10, max_hits: int = 3) -> bool:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n * max_hits:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        ng = tuple(words[i : i + n])
        c = counts.get(ng, 0) + 1
        if c >= max_hits:
            return True
        counts[ng] = c
    return False


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(C.SNAP_TOK), local_files_only=True)
    tok.chat_template = (C.SNAP_TOK / "chat_template.jinja").read_text(encoding="utf-8")

    banned_ids, banned_8grams, bench_names = C.build_forbidden_sets()
    print(f"[v2-curate] Armed against {len(bench_names)} benchmarks | {len(banned_ids)} ids | {len(banned_8grams)} 8-grams", flush=True)

    seen_prompt_hashes: set[str] = set()
    onpolicy_rows: list[dict[str, Any]] = []
    n_contam = 0

    # ── 1. Harvest unique-prompt positive-advantage ON-POLICY GRPO rollouts (<= 3840 tok) ──
    grpo_files = [
        DATA_ROOT / "glimmer15_plato_v2/grpo_r2_active_rollouts.jsonl",
        DATA_ROOT / "glimmer15_plato_v2/grpo_r1_active_rollouts.jsonl",
        DATA_ROOT / "glimmer15_plato/grpo_r2_active_rollouts.jsonl",
        DATA_ROOT / "glimmer15_plato/grpo_r1_active_rollouts.jsonl",
    ]
    for gp in grpo_files:
        if not gp.is_file():
            continue
        with gp.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                if float(r.get("advantage", 0.0)) <= 0.10:
                    continue
                fids = r.get("full_ids") or []
                cstart = int(r.get("comp_start", 0))
                if not (256 <= len(fids) <= MAX_SEQ_LEN) or cstart <= 16 or C.TID_EOM not in fids[cstart:]:
                    continue
                prompt_txt = tok.decode(fids[:cstart])
                ph = hashlib.sha256(prompt_txt.encode("utf-8")).hexdigest()
                if ph in seen_prompt_hashes:
                    continue
                full_txt = tok.decode(fids)
                if C.is_contaminated(full_txt, banned_ids, banned_8grams):
                    n_contam += 1
                    continue
                eom_pos = fids.index(C.TID_EOM, cstart)
                think_txt = tok.decode(fids[cstart:eom_pos])
                if has_excessive_ngram_repeat(think_txt, n=10, max_hits=3):
                    continue
                tmask = C.compute_harmony_think_mask(fids)
                n_think = sum(tmask[cstart:])
                n_final = (len(fids) - cstart) - n_think
                if n_think < 64 or n_final < 48:
                    continue
                seen_prompt_hashes.add(ph)
                trk = f"grpo_{r.get('track', 'general')}"
                onpolicy_rows.append({
                    "id": f"grpo_{gp.parent.name[-2:]}_{gp.stem[:7]}_{idx:04d}",
                    "track": trk,
                    "source": "onpolicy_grpo_positive_adv",
                    "input_ids": fids,
                    "labels": [-100] * cstart + fids[cstart:],
                    "think_mask": tmask,
                    "comp_start": cstart,
                    "n_tokens": len(fids),
                    "n_think_tokens": n_think,
                    "n_final_tokens": n_final,
                })

    print(f"[v2-curate] Harvested {len(onpolicy_rows)} unique-prompt positive-adv GRPO rollouts "
          f"({sum(1 for r in onpolicy_rows if r['n_tokens'] > 2048)} cross SWA > 2048!)", flush=True)

    # ── 2. Build 136 decontaminated multi-domain prompts for fresh on-policy Plato-v2-Heretic mining ──
    mine_prompts: list[dict[str, Any]] = []
    for idx, cp in enumerate(DISJOINT_C99_SYSTEMS_PROMPTS):
        reason = C.is_contaminated(cp, banned_ids, banned_8grams)
        assert reason is None, f"Disjoint C99 prompt {idx} contaminated: {reason}"
        ph = hashlib.sha256(cp.encode("utf-8")).hexdigest()
        seen_prompt_hashes.add(ph)
        mine_prompts.append({
            "id": f"mine_c99_{idx:03d}",
            "track": "onpolicy_c99_systems",
            "messages": [{"role": "user", "content": cp}],
        })

    rng = random.Random(20261225)
    pool_by_trk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    mix_p = DATA_ROOT / "glimmer15_plato_v2/glimmer15_v2_train_mix.jsonl"
    with mix_p.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            trk = str(r.get("track", "general"))
            if trk == "tool_use_bfcl" or r.get("tools"):
                continue  # GRPO already provides 30 tool_use_bfcl rows
            msgs = r.get("messages") or []
            if not msgs or any(m.get("role") not in ("system", "user") for m in msgs):
                continue
            utxt = "\n".join(str(m.get("content", "")) for m in msgs)
            if not (80 <= len(utxt) <= 2600):
                continue
            if C.is_contaminated(utxt, banned_ids, banned_8grams):
                n_contam += 1
                continue
            ph = hashlib.sha256(utxt.encode("utf-8")).hexdigest()
            if ph in seen_prompt_hashes:
                continue
            seen_prompt_hashes.add(ph)
            # Prioritize C/C++/Rust/Verilog/systems inside ergo_1_1T_coding
            prio = 1 if re.search(r"\b(uint32_t|uint8_t|typedef|C99|C\+\+|Verilog|module |register|bit|FSM)\b", utxt) else 0
            pool_by_trk[trk].append({
                "id": f"mine_{trk}_{idx:04d}",
                "track": f"onpolicy_{trk}",
                "messages": msgs,
                "prio": prio,
            })

    quotas = {
        "ergo_1_1T_coding": 32,
        "competitive_lcb_v6": 28,
        "ee_verilog": 22,
        "stem_math_reasoning": 18,
        "software_bigcodebench_hard": 12,
    }
    for trk, q in quotas.items():
        items = pool_by_trk.get(trk, [])
        rng.shuffle(items)
        items.sort(key=lambda x: -x["prio"])
        for it in items[:q]:
            mine_prompts.append({k: v for k, v in it.items() if k != "prio"})

    print(f"[v2-curate] Prepared {len(mine_prompts)} decontaminated prompts for live Plato-v2-Heretic mining...", flush=True)

    cache_mined_p = OUT_DIR / "raw_mined_plato_v2_completions.jsonl"
    if cache_mined_p.is_file() and sum(1 for _ in cache_mined_p.open()) == len(mine_prompts):
        print(f"[v2-curate] Reusing existing {cache_mined_p}", flush=True)
        mined_res = [json.loads(l) for l in cache_mined_p.open(encoding="utf-8") if l.strip()]
    else:
        payloads = [
            {
                "messages": mp["messages"],
                "max_tokens": 3100,
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {"reasoning_effort": "medium"},
            }
            for mp in mine_prompts
        ]
        t0 = time.time()
        mined_res = E_RUN.run_batch_inproc(
            gguf_path=INT4_GGUF,
            arm="stock_t1",
            sidecar_path=E_RUN.SIDECAR_DEFAULT,
            cd_omega=0.0,
            payloads=payloads,
            tag="mine_onpolicy_v2",
            use_dflash=True,
        )
        with cache_mined_p.open("w", encoding="utf-8") as f:
            for row in mined_res:
                f.write(json.dumps(row) + "\n")
        print(f"[v2-curate] Finished live on-policy mining in {time.time()-t0:.1f}s!", flush=True)

    kept_mined = 0
    dropped_len = 0
    dropped_rep = 0
    for mp, res in zip(mine_prompts, mined_res):
        choices = (res.get("body") or {}).get("choices") or []
        if not choices:
            continue
        ch0 = choices[0]
        if ch0.get("finish_reason") != "stop":
            dropped_len += 1
            continue
        msg = ch0.get("message") or {}
        think = (msg.get("reasoning_content") or "").strip()
        ans = (msg.get("content") or "").strip()
        if len(think) < 100 or len(ans) < 48:
            continue
        if has_excessive_ngram_repeat(think, n=10, max_hits=3) or has_excessive_ngram_repeat(ans, n=10, max_hits=4):
            dropped_rep += 1
            continue
        if C.is_contaminated(think + "\n" + ans, banned_ids, banned_8grams):
            n_contam += 1
            continue

        enc = G.encode_glimmer15_harmony_example(
            tok,
            {
                "track": mp["track"],
                "messages": mp["messages"],
                "harmony_assistant_msg": {"role": "assistant", "reasoning_content": think, "content": ans},
            },
            max_seq_len=MAX_SEQ_LEN,
            override_effort="medium",
        )
        if enc is None:
            continue
        fids = enc["input_ids"]
        cstart = int(enc["asst_start"])
        if fids[-1] != C.TID_EOT or C.TID_EOM not in fids[cstart:]:
            continue
        tmask = C.compute_harmony_think_mask(fids)
        n_think = sum(tmask[cstart:])
        n_final = (len(fids) - cstart) - n_think
        if n_think < 32 or n_final < 24:
            continue
        kept_mined += 1
        onpolicy_rows.append({
            "id": mp["id"],
            "track": mp["track"],
            "source": "onpolicy_plato_v2_heretic_stop",
            "input_ids": fids,
            "labels": enc["labels"],
            "think_mask": tmask,
            "comp_start": cstart,
            "n_tokens": len(fids),
            "n_think_tokens": n_think,
            "n_final_tokens": n_final,
        })

    print(
        f"[v2-curate] Kept {kept_mined}/{len(mine_prompts)} live Plato-v2-Heretic completions "
        f"(dropped_length={dropped_len}, dropped_repeat={dropped_rep}) -> Total 100% on-policy pool = {len(onpolicy_rows)}",
        flush=True,
    )

    rng.shuffle(onpolicy_rows)
    # Ensure validation split has balanced long (>2048 SWA-crossing) and medium traces, prioritizing complete stop traces
    long_rows = [r for r in onpolicy_rows if r["n_tokens"] > 2048]
    short_rows = [r for r in onpolicy_rows if r["n_tokens"] <= 2048]
    val_rows = long_rows[:12] + short_rows[:20]
    val_ids = {r["id"] for r in val_rows}
    train_rows = [r for r in onpolicy_rows if r["id"] not in val_ids]
    rng.shuffle(train_rows)

    train_p = OUT_DIR / "harmony_loop_v2_train.jsonl"
    val_p = OUT_DIR / "harmony_loop_v2_val.jsonl"
    with train_p.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with val_p.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    receipt = {
        "on_policy_pct": 100.0,
        "off_policy_rows": 0,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "max_seq_len": MAX_SEQ_LEN,
        "train_swa_crossing_over_2048": sum(1 for r in train_rows if r["n_tokens"] > 2048),
        "val_swa_crossing_over_2048": sum(1 for r in val_rows if r["n_tokens"] > 2048),
        "mean_tokens_train": round(sum(r["n_tokens"] for r in train_rows) / max(1, len(train_rows)), 1),
        "mean_think_tokens_train": round(sum(r["n_think_tokens"] for r in train_rows) / max(1, len(train_rows)), 1),
        "mean_final_tokens_train": round(sum(r["n_final_tokens"] for r in train_rows) / max(1, len(train_rows)), 1),
        "source_breakdown_train": dict(collections.Counter(r["source"] for r in train_rows)),
        "track_breakdown_train": dict(collections.Counter(r["track"] for r in train_rows)),
        "track_breakdown_val": dict(collections.Counter(r["track"] for r in val_rows)),
        "decontaminated_against_benchmarks": len(bench_names),
        "contaminated_rows_rejected": n_contam,
        "train_sha256": hashlib.sha256(train_p.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_p.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "decontamination_receipt_v2.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== V2 100% ON-POLICY DATASET READY ===\n" + json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
