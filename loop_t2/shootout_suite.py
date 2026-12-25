#!/usr/bin/env python3
"""
Disjoint 18-Task Hard Multi-Constraint Engineering Shootout Suite (`shootout_suite.py`)
=======================================================================================
Designed to discriminate Recurrent Depth (`Phase-Gated T=2 + LoopCD`) against both
Unmodified Stock (`T=1`) and Same-Adapter Control (`T=1` w/ Core + Coda LoRA) on
`Muse-Glimmer-1.5-30B-Plato-v2-Heretic` (`EvoPress-12GB` & `INT4-Q4_K`).

Tracks (18 tasks, 100% disjoint from `bench_glimmer15_vs_plato_v5.py` and `eval_glimmer15_plato_shootout.py`):
  Track A (6 tasks): Multi-Bug Bare-Metal C99 Firmware, DSP & Protocol Repair (3 interacting bugs each)
  Track B (6 tasks): Hard Multi-Constraint Combinatorial & Data-Structure Synthesis (Python 3)
  Track C (6 tasks): Cycle-Exact Silicon, Cache Coherence, Bus Protocol, Sensor Fusion & ECC Simulators

Every task includes a deterministic machine verifier (`gcc -O2 -std=c99` or Python property tests)
plus a reference oracle solution verified at `--self-test` time (`18/18` PASS required).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def extract_code_block(text: str, lang_hint: str = "") -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"<\|start\|>assistant\s+to=self<\|message\|>.*?<\|eom\|>", "", cleaned, flags=re.DOTALL)
    patterns = []
    if lang_hint:
        patterns.append(rf"```(?:{lang_hint})\s*\n(.*?)```")
    patterns.append(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```")
    for pat in patterns:
        matches = re.findall(pat, cleaned, flags=re.DOTALL | re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    return cleaned.strip()


def run_c99_harness(candidate_c: str, test_main_c: str) -> tuple[bool, str]:
    code = re.sub(r"\bint\s+main\s*\([^)]*\)\s*\{.*", "", candidate_c, flags=re.DOTALL)
    full_src = (
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
        "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <assert.h>\n\n"
        + code
        + "\n\n"
        + test_main_c
    )
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "cand.c"
        exe_p = Path(td) / "cand"
        src_p.write_text(full_src, encoding="utf-8")
        comp = subprocess.run(
            ["gcc", "-O2", "-std=c99", str(src_p), "-lm", "-o", str(exe_p)],
            capture_output=True,
            text=True,
            timeout=12,
        )
        if comp.returncode != 0:
            return False, "compile_err: " + comp.stderr.strip()[-350:]
        run = subprocess.run([str(exe_p)], capture_output=True, text=True, timeout=8)
        ok = run.returncode == 0 and "HARNESS_PASS" in run.stdout
        return ok, (run.stdout + run.stderr).strip()[-350:]


def run_py_harness(candidate_py: str, test_py: str) -> tuple[bool, str]:
    full_py = candidate_py + "\n\n" + test_py + "\nprint('HARNESS_PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full_py)
        p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=14)
        ok = r.returncode == 0 and "HARNESS_PASS" in r.stdout
        return ok, (r.stdout + r.stderr).strip()[-350:]
    except Exception as exc:
        return False, str(exc)
    finally:
        Path(p).unlink(missing_ok=True)


TASKS: list[dict[str, Any]] = [
    # =========================================================================
    # TRACK A: 6 Multi-Bug Embedded C99 Firmware, DSP & Protocol Repair Tasks
    # =========================================================================
    {
        "id": "A1_c99_canfd_dlc_crc15_rx",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["canfd_dlc_to_len", "can_crc15", "can_destuff_bits"],
        "prompt": r"""Fix ALL bugs in the following bare-metal C99 CAN / CAN-FD helper module.
Specifications:
1. `size_t canfd_dlc_to_len(uint8_t dlc)`: maps 4-bit `dlc` (`0..15`, mask low 4 bits) to CAN-FD payload byte length: `0..8 -> dlc`, `9->12`, `10->16`, `11->20`, `12->24`, `13->32`, `14->48`, `15->64`.
2. `uint16_t can_crc15(const uint8_t *bits, size_t n_bits)`: computes classic CAN 15-bit CRC over `n_bits` unpacked bit values (`bits[i]` is `0` or `1`, MSB-first stream) with polynomial `0x4599`, initial value `0x0000`, no final XOR, returning a 15-bit value (`0..0x7FFF`).
3. `int can_destuff_bits(const uint8_t *in_bits, size_t n_in, uint8_t *out_bits, size_t max_out)`: removes classic CAN dynamic stuff bits (after 5 consecutive identical bits IN THE TRANSMITTED STREAM `in_bits`, the transmitter inserts 1 complementary stuff bit; if the 6th bit after 5 identical bits is NOT complementary — i.e. 6 identical bits in a row — return `-1` for stuff error; if output exceeds `max_out`, return `-2`). Note: a valid stuff bit itself starts the consecutive-bit run of its own polarity at length `1`! Return number of destuffed output bits.

Buggy code:
```c
size_t canfd_dlc_to_len(uint8_t dlc) {
    static const uint8_t tbl[16] = {0,1,2,3,4,5,6,7,8,12,16,20,24,32,48,60};
    return tbl[dlc];
}

uint16_t can_crc15(const uint8_t *bits, size_t n_bits) {
    uint16_t crc = 0x7FFF;
    for (size_t i = 0; i < n_bits; ++i) {
        uint16_t nxt = (uint16_t)((bits[i] & 1u) ^ ((crc >> 14) & 1u));
        crc = (uint16_t)((crc << 1) & 0x7FFFu);
        if (nxt) {
            crc ^= 0x4599u;
        }
    }
    return crc;
}

int can_destuff_bits(const uint8_t *in_bits, size_t n_in, uint8_t *out_bits, size_t max_out) {
    if (n_in == 0) return 0;
    size_t out_n = 0;
    uint8_t prev = in_bits[0] & 1u;
    int run = 0;
    for (size_t i = 0; i < n_in; ++i) {
        uint8_t b = in_bits[i] & 1u;
        if (run == 5) {
            if (b == prev) return -1;
            prev = b;
            run = 0;
            continue;
        }
        if (out_n >= max_out) return -2;
        out_bits[out_n++] = b;
        if (b == prev) run++;
        else { prev = b; run = 1; }
    }
    return (int)out_n;
}
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
size_t canfd_dlc_to_len(uint8_t dlc) {
    static const uint8_t tbl[16] = {0,1,2,3,4,5,6,7,8,12,16,20,24,32,48,64};
    return tbl[dlc & 0x0Fu];
}

uint16_t can_crc15(const uint8_t *bits, size_t n_bits) {
    uint16_t crc = 0x0000u;
    for (size_t i = 0; i < n_bits; ++i) {
        uint16_t nxt = (uint16_t)((bits[i] & 1u) ^ ((crc >> 14) & 1u));
        crc = (uint16_t)((crc << 1) & 0x7FFFu);
        if (nxt) {
            crc ^= 0x4599u;
        }
    }
    return crc;
}

int can_destuff_bits(const uint8_t *in_bits, size_t n_in, uint8_t *out_bits, size_t max_out) {
    if (n_in == 0) return 0;
    size_t out_n = 0;
    uint8_t prev = 0xFFu;
    int run = 0;
    for (size_t i = 0; i < n_in; ++i) {
        uint8_t b = in_bits[i] & 1u;
        if (run == 5) {
            if (b == prev) return -1;
            prev = b;
            run = 1;
            continue;
        }
        if (out_n >= max_out) return -2;
        out_bits[out_n++] = b;
        if (b == prev) {
            run++;
        } else {
            prev = b;
            run = 1;
        }
    }
    return (int)out_n;
}
""",
        "test": r"""
static int ref_stuff(const uint8_t *raw, size_t n, uint8_t *tx) {
    size_t k = 0;
    uint8_t prev = 0xFF;
    int run = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = raw[i] & 1u;
        tx[k++] = b;
        if (b == prev) run++;
        else { prev = b; run = 1; }
        if (run == 5) {
            uint8_t sb = b ^ 1u;
            tx[k++] = sb;
            prev = sb;
            run = 1;
        }
    }
    return (int)k;
}

int main(void) {
    const size_t exp_dlc[16] = {0,1,2,3,4,5,6,7,8,12,16,20,24,32,48,64};
    for (int i = 0; i < 32; ++i) {
        assert(canfd_dlc_to_len((uint8_t)i) == exp_dlc[i & 15]);
    }
    // Single 1-bit -> crc = 0x4599
    uint8_t b1[1] = {1};
    assert(can_crc15(b1, 1) == 0x4599u);
    uint8_t b15[16] = {1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    // After 1 bit -> 0x4599; shifting 15 zeros through LFSR
    uint16_t ref = 0;
    for (int i = 0; i < 16; ++i) {
        uint16_t fb = (b15[i] ^ ((ref >> 14) & 1u));
        ref = (uint16_t)((ref << 1) & 0x7FFFu);
        if (fb) ref ^= 0x4599u;
    }
    assert(can_crc15(b15, 16) == ref);

    // Crucial Cascaded Stuff-Bit Test: 5 zeros -> stuff 1 -> 4 ones -> MUST trigger another stuff 0!
    // Raw = [0,0,0,0,0, 1,1,1,1, 1,0]
    uint8_t raw[11] = {0,0,0,0,0, 1,1,1,1, 1,0};
    uint8_t tx[32], rx[32];
    int tx_n = ref_stuff(raw, 11, tx);
    assert(tx_n == 13); // 2 stuff bits inserted because stuff '1' counted toward the run of five 1s!
    int rx_n = can_destuff_bits(tx, (size_t)tx_n, rx, 32);
    assert(rx_n == 11 && memcmp(raw, rx, 11) == 0);

    // Error cases
    uint8_t bad6[6] = {1,1,1,1,1,1};
    assert(can_destuff_bits(bad6, 6, rx, 32) == -1);
    assert(can_destuff_bits(tx, (size_t)tx_n, rx, 10) == -2);
    assert(can_destuff_bits(tx, 0, rx, 0) == 0);
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },
    {
        "id": "A2_c99_q15_biquad_df2t_sat",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["q15_biquad_t", "q15_biquad_step"],
        "prompt": r"""Fix ALL bugs in this bare-metal C99 fixed-point Q1.15 Direct-Form II Transposed biquad filter.
Specifications:
- Input `x` and output `y` are signed `Q1.15` (`int16_t`, `[-32768, 32767]`).
- Coefficients `b0, b1, b2, a1, a2` are signed `Q2.14` (`int16_t`, where `+1.0 == 16384`), following the standard difference equation:
  `y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]`.
- Internal delay states `s1, s2` are signed `Q3.29` (`int32_t`, matching the `Q1.15 * Q2.14 = Q3.29` product scale):
  1. Compute full 64-bit accumulator `acc64 = (int64_t)b0 * x + s1` (in `Q3.29`).
  2. Convert `acc64` from `Q3.29` to `Q1.15` using symmetric round-to-nearest-up (`(acc64 + (1LL << 13)) >> 14`) and saturate to `int16_t` (`[-32768, 32767]`) to obtain `y`.
  3. Update delay states in `int64_t` (using the saturated `y`) and saturate each state to `int32_t` (`[INT32_MIN, INT32_MAX]`):
     `s1_next = b1 * x - a1 * y + s2`
     `s2_next = b2 * x - a2 * y`

Buggy code:
```c
typedef struct {
    int16_t b0, b1, b2;
    int16_t a1, a2;
    int32_t s1, s2;
} q15_biquad_t;

static inline int16_t sat16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

int16_t q15_biquad_step(q15_biquad_t *f, int16_t x) {
    int32_t acc = (int32_t)f->b0 * (int32_t)x + f->s1;
    int16_t y = sat16((acc + (1 << 14)) >> 15);
    f->s1 = (int32_t)f->b1 * x + (int32_t)f->a1 * y + f->s2;
    f->s2 = (int32_t)f->b2 * x + (int32_t)f->a2 * y;
    return y;
}
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
#include <limits.h>

typedef struct {
    int16_t b0, b1, b2;
    int16_t a1, a2;
    int32_t s1, s2;
} q15_biquad_t;

static inline int16_t sat16_i64(int64_t v) {
    if (v > 32767LL) return 32767;
    if (v < -32768LL) return -32768;
    return (int16_t)v;
}

static inline int32_t sat32_i64(int64_t v) {
    if (v > (int64_t)INT32_MAX) return INT32_MAX;
    if (v < (int64_t)INT32_MIN) return INT32_MIN;
    return (int32_t)v;
}

int16_t q15_biquad_step(q15_biquad_t *f, int16_t x) {
    int64_t acc64 = (int64_t)f->b0 * (int64_t)x + (int64_t)f->s1;
    int16_t y = sat16_i64((acc64 + (1LL << 13)) >> 14);
    int64_t ns1 = (int64_t)f->b1 * (int64_t)x - (int64_t)f->a1 * (int64_t)y + (int64_t)f->s2;
    int64_t ns2 = (int64_t)f->b2 * (int64_t)x - (int64_t)f->a2 * (int64_t)y;
    f->s1 = sat32_i64(ns1);
    f->s2 = sat32_i64(ns2);
    return y;
}
""",
        "test": r"""
#include <limits.h>
int main(void) {
    // 1. Unity pass-through: b0 = +1.0 (16384), others = 0
    q15_biquad_t u = {16384, 0, 0, 0, 0, 0, 0};
    assert(q15_biquad_step(&u, 12345) == 12345);
    assert(q15_biquad_step(&u, -32768) == -32768);

    // 2. First-order lowpass: b0=0.5(8192), b1=0.5(8192), a1=-0.5(-8192) -> y[n] = 0.5*x[n] + 0.5*x[n-1] + 0.5*y[n-1]
    q15_biquad_t lp = {8192, 8192, 0, -8192, 0, 0, 0};
    int16_t y0 = q15_biquad_step(&lp, 10000); // 5000
    int16_t y1 = q15_biquad_step(&lp, 10000); // 5000 + 5000 + 2500 = 12500
    assert(y0 == 5000);
    assert(y1 == 12500);

    // 3. Extreme int32 overflow & saturation torture test: b0=32767 (~+2.0), s1=INT32_MAX, x=32767
    q15_biquad_t ov = {32767, 32767, 32767, -32768, -32768, INT32_MAX, INT32_MAX};
    int16_t y_ov = q15_biquad_step(&ov, 32767);
    assert(y_ov == 32767);
    assert(ov.s1 == INT32_MAX);
    assert(ov.s2 == (int32_t)(32767LL * 32767LL - (-32768LL) * 32767LL));

    q15_biquad_t uv = {32767, 32767, 32767, -32768, -32768, INT32_MIN, INT32_MIN};
    int16_t y_uv = q15_biquad_step(&uv, -32768);
    assert(y_uv == -32768);
    assert(uv.s1 == INT32_MIN);
    assert(uv.s2 == (int32_t)(32767LL * (-32768LL) - (-32768LL) * (-32768LL)));
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },
    {
        "id": "A3_c99_buddy_allocator_coalesce",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["buddy64_t", "buddy64_init", "buddy64_alloc", "buddy64_free"],
        "prompt": r"""Fix ALL bugs in this zero-malloc 64-unit embedded power-of-2 buddy allocator (`orders 0..6`, total pool = `64` minimal blocks indexed `0..63`).
Specifications:
- `void buddy64_init(buddy64_t *b)`: resets allocator so a single free block at `offset=0, order=6` (`64` units) is available.
- `int buddy64_alloc(buddy64_t *b, uint8_t order)`: allocates a block of size `1 << order` (`0 <= order <= 6`), always picking the **lowest free block offset** at the smallest available order `>= order`, splitting larger blocks down to `order` (putting the upper buddy into free lists), recording the allocated block's `order`, and returning its base offset `0..63` (or `-1` if `order > 6` or out of memory).
- `int buddy64_free(buddy64_t *b, int offset)`: frees a currently-allocated block starting at `offset` (`0..63`), returning `-1` on invalid/unallocated/double-free `offset`, or `0` on success. On success, recursively coalesces with its buddy (`buddy = offset ^ (1 << ord)`) ONLY when the buddy is currently **completely free at the exact same order `ord`** (not split or allocated at a smaller/larger order!), up to `order 6`.

Buggy code:
```c
typedef struct {
    uint64_t free_mask[7];
    int8_t   alloc_ord[64];
} buddy64_t;

void buddy64_init(buddy64_t *b) {
    memset(b, 0, sizeof(*b));
    memset(b->alloc_ord, -1, sizeof(b->alloc_ord));
    b->free_mask[6] = 1ULL;
}

int buddy64_alloc(buddy64_t *b, uint8_t order) {
    if (order > 6) return -1;
    uint8_t k = order;
    while (k <= 6 && b->free_mask[k] == 0) k++;
    if (k > 6) return -1;
    int off = __builtin_ctzll(b->free_mask[k]);
    b->free_mask[k] &= ~(1ULL << off);
    while (k > order) {
        k--;
        int upper = off + (1 << k);
        b->free_mask[k] |= (1ULL << (upper >> k));
    }
    b->alloc_ord[off] = (int8_t)order;
    return off;
}

int buddy64_free(buddy64_t *b, int offset) {
    if (offset < 0 || offset >= 64 || b->alloc_ord[offset] < 0) return -1;
    uint8_t k = (uint8_t)b->alloc_ord[offset];
    b->alloc_ord[offset] = -1;
    while (k < 6) {
        int buddy = offset ^ (1 << k);
        if (!(b->free_mask[k] & (1ULL << buddy))) break;
        b->free_mask[k] &= ~(1ULL << buddy);
        if (buddy < offset) offset = buddy;
        k++;
    }
    b->free_mask[k] |= (1ULL << offset);
    return 0;
}
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
typedef struct {
    uint64_t free_mask[7];
    int8_t   alloc_ord[64];
} buddy64_t;

void buddy64_init(buddy64_t *b) {
    memset(b, 0, sizeof(*b));
    memset(b->alloc_ord, -1, sizeof(b->alloc_ord));
    b->free_mask[6] = 1ULL;
}

int buddy64_alloc(buddy64_t *b, uint8_t order) {
    if (order > 6) return -1;
    uint8_t k = order;
    while (k <= 6 && b->free_mask[k] == 0) k++;
    if (k > 6) return -1;
    int off = __builtin_ctzll(b->free_mask[k]);
    b->free_mask[k] &= ~(1ULL << off);
    while (k > order) {
        k--;
        int upper = off + (1 << k);
        b->free_mask[k] |= (1ULL << upper);
    }
    b->alloc_ord[off] = (int8_t)order;
    return off;
}

int buddy64_free(buddy64_t *b, int offset) {
    if (offset < 0 || offset >= 64 || b->alloc_ord[offset] < 0) return -1;
    uint8_t k = (uint8_t)b->alloc_ord[offset];
    b->alloc_ord[offset] = -1;
    while (k < 6) {
        int buddy = offset ^ (1 << k);
        if (!(b->free_mask[k] & (1ULL << buddy))) break;
        b->free_mask[k] &= ~(1ULL << buddy);
        if (buddy < offset) offset = buddy;
        k++;
    }
    b->free_mask[k] |= (1ULL << offset);
    return 0;
}
""",
        "test": r"""
int main(void) {
    buddy64_t b;
    buddy64_init(&b);
    assert(buddy64_alloc(&b, 7) == -1);

    int a0 = buddy64_alloc(&b, 0); // 0 (size 1)
    int a1 = buddy64_alloc(&b, 0); // 1 (size 1)
    int a4 = buddy64_alloc(&b, 4); // 16 (size 16)
    int a5 = buddy64_alloc(&b, 5); // 32 (size 32)
    assert(a0 == 0 && a1 == 1 && a4 == 16 && a5 == 32);
    // Remaining space: 2..15 (2+4+8 = 14 units), so order 4 (16) must fail!
    assert(buddy64_alloc(&b, 4) == -1);
    int a3 = buddy64_alloc(&b, 3); // 8 (size 8)
    assert(a3 == 8);

    // Double-free / unallocated checks
    assert(buddy64_free(&b, 2) == -1);
    assert(buddy64_free(&b, -1) == -1);
    assert(buddy64_free(&b, 64) == -1);

    // Free everything out-of-order and verify full coalesce back to order 6 at offset 0!
    assert(buddy64_free(&b, a1) == 0);
    assert(buddy64_free(&b, a1) == -1); // double free!
    assert(buddy64_free(&b, a5) == 0);
    assert(buddy64_free(&b, a3) == 0);
    assert(buddy64_free(&b, a0) == 0);
    assert(buddy64_free(&b, a4) == 0);

    int full = buddy64_alloc(&b, 6);
    assert(full == 0);
    assert(buddy64_alloc(&b, 0) == -1);
    assert(buddy64_free(&b, full) == 0);
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },
    {
        "id": "A4_c99_tcp_wrap_reassembly",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["tcp_reasm_t", "tcp_reasm_init", "tcp_reasm_ingest", "tcp_reasm_read"],
        "prompt": r"""Fix ALL bugs in this zero-malloc C99 TCP out-of-order reassembly window (`WINDOW = 256` bytes) supporting 32-bit RFC-1982 wrap-around sequence numbers (`0xFFFFFFF0 -> 0x00000010`).
Specifications:
- `rcv_nxt` is the next unread byte sequence number expected by the application; the buffer holds unread in-window bytes `[rcv_nxt, rcv_nxt + 256)`.
- Notice: unread bytes already contiguous at `[rcv_nxt, rcv_nxt + contig)` occupy part of the 256-byte circular buffer until `tcp_reasm_read` drains them!
- `int tcp_reasm_ingest(tcp_reasm_t *r, uint32_t seq, const uint8_t *data, size_t len)`:
  - Uses signed 32-bit modular arithmetic `(int32_t)(a - b)` to compare sequence numbers around `2^32` wrap.
  - Trims any prefix before `rcv_nxt` (already delivered/acked) and any suffix at or beyond `rcv_nxt + 256` (outside receive window).
  - If no bytes of `[seq, seq + len)` overlap `[rcv_nxt, rcv_nxt + 256)`, does nothing and returns current contiguous readable byte count (`0..256`).
  - Otherwise writes overlapping payload bytes into the circular buffer (indexing by `(byte_seq) & 0xFF` or offset from `rcv_nxt`) and marks their validity bitmap, then returns the updated contiguous readable byte count starting at `rcv_nxt` (`0..256`).
- `size_t tcp_reasm_read(tcp_reasm_t *r, uint8_t *out, size_t max_len)`:
  - Copies up to `min(max_len, contiguous_ready)` contiguous valid bytes starting at `rcv_nxt` into `out`, clears their validity flags so those window slots open up for `[old_end, new_end)`, advances `rcv_nxt` by the number of bytes read, and returns the count read.

Buggy code:
```c
typedef struct {
    uint32_t rcv_nxt;
    uint8_t  buf[256];
    uint8_t  valid[256];
} tcp_reasm_t;

void tcp_reasm_init(tcp_reasm_t *r, uint32_t isn) {
    memset(r, 0, sizeof(*r));
    r->rcv_nxt = isn;
}

int tcp_reasm_ingest(tcp_reasm_t *r, uint32_t seq, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint32_t s = seq + (uint32_t)i;
        if (s < r->rcv_nxt || s >= r->rcv_nxt + 256u) continue;
        uint8_t slot = (uint8_t)(s - r->rcv_nxt);
        r->buf[slot] = data[i];
        r->valid[slot] = 1;
    }
    int ready = 0;
    while (ready < 256 && r->valid[ready]) ready++;
    return ready;
}

size_t tcp_reasm_read(tcp_reasm_t *r, uint8_t *out, size_t max_len) {
    size_t n = 0;
    while (n < max_len && n < 256 && r->valid[n]) {
        out[n] = r->buf[n];
        r->valid[n] = 0;
        n++;
    }
    r->rcv_nxt += (uint32_t)n;
    return n;
}
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
typedef struct {
    uint32_t rcv_nxt;
    uint8_t  buf[256];
    uint8_t  valid[256];
} tcp_reasm_t;

void tcp_reasm_init(tcp_reasm_t *r, uint32_t isn) {
    memset(r, 0, sizeof(*r));
    r->rcv_nxt = isn;
}

static int tcp_contig_ready(const tcp_reasm_t *r) {
    int ready = 0;
    while (ready < 256 && r->valid[(r->rcv_nxt + (uint32_t)ready) & 0xFFu]) {
        ready++;
    }
    return ready;
}

int tcp_reasm_ingest(tcp_reasm_t *r, uint32_t seq, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        uint32_t s = seq + (uint32_t)i;
        int32_t off = (int32_t)(s - r->rcv_nxt);
        if (off < 0 || off >= 256) continue;
        uint8_t slot = (uint8_t)(s & 0xFFu);
        r->buf[slot] = data[i];
        r->valid[slot] = 1;
    }
    return tcp_contig_ready(r);
}

size_t tcp_reasm_read(tcp_reasm_t *r, uint8_t *out, size_t max_len) {
    size_t n = 0;
    while (n < max_len && n < 256) {
        uint8_t slot = (uint8_t)(r->rcv_nxt & 0xFFu);
        if (!r->valid[slot]) break;
        out[n++] = r->buf[slot];
        r->valid[slot] = 0;
        r->rcv_nxt += 1u;
    }
    return n;
}
""",
        "test": r"""
int main(void) {
    tcp_reasm_t r;
    // Start 6 bytes before 32-bit wrap!
    uint32_t isn = 0xFFFFFFFAu;
    tcp_reasm_init(&r, isn);

    // Out-of-order segment across wrap: [isn+4 .. isn+10) = "EFGHIJ"
    assert(tcp_reasm_ingest(&r, isn + 4u, (const uint8_t *)"EFGHIJ", 6) == 0);
    // Overlapping retransmit before isn and bridging gap: [isn-2 .. isn+5) = "xxABCDE"
    assert(tcp_reasm_ingest(&r, isn - 2u, (const uint8_t *)"xxABCDE", 7) == 10);

    // Partial read of 3 bytes ("ABC") — critical test of circular indexing after rcv_nxt advances!
    uint8_t out[300];
    assert(tcp_reasm_read(&r, out, 3) == 3);
    assert(memcmp(out, "ABC", 3) == 0);

    // Ingest segment at tail of shifted window: [isn+10 .. isn+13) = "KLM"
    assert(tcp_reasm_ingest(&r, isn + 10u, (const uint8_t *)"KLM", 3) == 10);
    assert(tcp_reasm_read(&r, out, 32) == 10);
    assert(memcmp(out, "DEFGHIJKLM", 10) == 0);
    assert(r.rcv_nxt == isn + 13u);

    // Full 256-byte window boundary test
    uint8_t big[260];
    for (int i = 0; i < 260; ++i) big[i] = (uint8_t)(i ^ 0x5Au);
    assert(tcp_reasm_ingest(&r, r.rcv_nxt, big, 260) == 256);
    assert(tcp_reasm_read(&r, out, 300) == 256);
    assert(memcmp(out, big, 256) == 0);
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },
    {
        "id": "A5_c99_smbus_pec_slave_fsm",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["smbus_slave_t", "smbus_crc8", "smbus_slave_init", "smbus_on_start", "smbus_on_rx_byte", "smbus_on_tx_byte"],
        "prompt": r"""Fix ALL bugs in this bare-metal C99 SMBus 2.0 Slave Read-Word + PEC (`CRC-8` poly `0x07`, init `0x00`) FSM for slave 7-bit address `0x48`.
SMBus Read-Word with PEC transaction sequence on the wire:
1. Master issues `START`, then sends `(slave_addr << 1) | 0` (`0x90`, Write) -> slave ACKs (`return true`).
2. Master sends 1-byte `command` (`reg` index `0..15`; if `reg >= 16`, slave NACKs `return false` and enters error/idle) -> slave ACKs (`return true`).
3. Master issues **Repeated START** (`smbus_on_start(s, true)`), then sends `(slave_addr << 1) | 1` (`0x91`, Read) -> slave ACKs (`return true`). (If repeated START arrives before `command` was latched, slave must NACK the read address!)
4. Master clocks 3 read bytes via `smbus_on_tx_byte(s)`:
   - Byte 0: `regs[cmd] & 0xFF` (low byte first — SMBus is little-endian!)
   - Byte 1: `(regs[cmd] >> 8) & 0xFF` (high byte second)
   - Byte 2: `PEC` = CRC-8 (`poly 0x07`, `init 0x00`, MSB-first) computed cumulatively over **ALL 5 preceding transaction bytes in wire order**: `[0x90, cmd, 0x91, data_lo, data_hi]`!
5. Any address byte not matching `s->addr7` (`7`-bit) must return `false` (NACK) and drop to idle. A non-repeated fresh `START` (`is_repeated == false`) always resets the transaction cleanly from Byte 0.

Buggy code:
```c
typedef struct {
    uint8_t  addr7;
    uint16_t regs[16];
    uint8_t  state;
    uint8_t  cmd;
    uint8_t  pec;
} smbus_slave_t;

uint8_t smbus_crc8(uint8_t crc, uint8_t data) {
    crc ^= data;
    for (int i = 0; i < 8; ++i) {
        if (crc & 0x80u) crc = (uint8_t)((crc << 1) ^ 0x07u);
        else crc <<= 1;
    }
    return crc;
}

void smbus_slave_init(smbus_slave_t *s, uint8_t addr7, const uint16_t regs[16]) {
    memset(s, 0, sizeof(*s));
    s->addr7 = addr7;
    memcpy(s->regs, regs, sizeof(s->regs));
}

void smbus_on_start(smbus_slave_t *s, bool is_repeated) {
    s->pec = 0;
    s->state = is_repeated ? 3 : 1;
}

bool smbus_on_rx_byte(smbus_slave_t *s, uint8_t byte) {
    if (s->state == 1) {
        if (byte != (uint8_t)(s->addr7 << 1)) { s->state = 0; return false; }
        s->pec = smbus_crc8(s->pec, byte);
        s->state = 2;
        return true;
    } else if (s->state == 2) {
        if (byte >= 16) { s->state = 0; return false; }
        s->cmd = byte;
        s->pec = smbus_crc8(s->pec, byte);
        return true;
    } else if (s->state == 3) {
        if (byte != (uint8_t)((s->addr7 << 1) | 1u)) { s->state = 0; return false; }
        s->state = 4;
        return true;
    }
    s->state = 0;
    return false;
}

uint8_t smbus_on_tx_byte(smbus_slave_t *s) {
    uint16_t v = s->regs[s->cmd];
    if (s->state == 4) {
        uint8_t hi = (uint8_t)(v >> 8);
        s->pec = smbus_crc8(s->pec, hi);
        s->state = 5;
        return hi;
    } else if (s->state == 5) {
        uint8_t lo = (uint8_t)(v & 0xFFu);
        s->pec = smbus_crc8(s->pec, lo);
        s->state = 6;
        return lo;
    } else if (s->state == 6) {
        s->state = 0;
        return s->pec;
    }
    return 0xFFu;
}
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
typedef struct {
    uint8_t  addr7;
    uint16_t regs[16];
    uint8_t  state;
    uint8_t  cmd;
    uint8_t  pec;
    bool     has_cmd;
} smbus_slave_t;

uint8_t smbus_crc8(uint8_t crc, uint8_t data) {
    crc ^= data;
    for (int i = 0; i < 8; ++i) {
        if (crc & 0x80u) crc = (uint8_t)((crc << 1) ^ 0x07u);
        else crc <<= 1;
    }
    return crc;
}

void smbus_slave_init(smbus_slave_t *s, uint8_t addr7, const uint16_t regs[16]) {
    memset(s, 0, sizeof(*s));
    s->addr7 = addr7;
    memcpy(s->regs, regs, sizeof(s->regs));
}

void smbus_on_start(smbus_slave_t *s, bool is_repeated) {
    if (!is_repeated) {
        s->pec = 0;
        s->has_cmd = false;
        s->state = 1;
    } else {
        s->state = s->has_cmd ? 3 : 0;
    }
}

bool smbus_on_rx_byte(smbus_slave_t *s, uint8_t byte) {
    if (s->state == 1) {
        if (byte != (uint8_t)(s->addr7 << 1)) { s->state = 0; s->has_cmd = false; return false; }
        s->pec = smbus_crc8(s->pec, byte);
        s->state = 2;
        return true;
    } else if (s->state == 2) {
        if (byte >= 16) { s->state = 0; s->has_cmd = false; return false; }
        s->cmd = byte;
        s->pec = smbus_crc8(s->pec, byte);
        s->has_cmd = true;
        s->state = 20;
        return true;
    } else if (s->state == 3) {
        if (!s->has_cmd || byte != (uint8_t)((s->addr7 << 1) | 1u)) {
            s->state = 0;
            s->has_cmd = false;
            return false;
        }
        s->pec = smbus_crc8(s->pec, byte);
        s->state = 4;
        return true;
    }
    s->state = 0;
    s->has_cmd = false;
    return false;
}

uint8_t smbus_on_tx_byte(smbus_slave_t *s) {
    uint16_t v = s->regs[s->cmd];
    if (s->state == 4) {
        uint8_t lo = (uint8_t)(v & 0xFFu);
        s->pec = smbus_crc8(s->pec, lo);
        s->state = 5;
        return lo;
    } else if (s->state == 5) {
        uint8_t hi = (uint8_t)((v >> 8) & 0xFFu);
        s->pec = smbus_crc8(s->pec, hi);
        s->state = 6;
        return hi;
    } else if (s->state == 6) {
        s->state = 0;
        s->has_cmd = false;
        return s->pec;
    }
    return 0xFFu;
}
""",
        "test": r"""
int main(void) {
    uint16_t regs[16] = {0};
    regs[5] = 0xBEEFu;
    regs[12] = 0x1234u;
    smbus_slave_t s;
    smbus_slave_init(&s, 0x48u, regs);

    // Premature repeated START without command must NACK
    smbus_on_start(&s, false);
    assert(smbus_on_rx_byte(&s, 0x90u) == true);
    smbus_on_start(&s, true);
    assert(smbus_on_rx_byte(&s, 0x91u) == false);

    // Valid Read-Word with PEC on reg 5 (0xBEEF -> lo=0xEF, hi=0xBE)
    smbus_on_start(&s, false);
    assert(smbus_on_rx_byte(&s, 0x90u) == true);
    assert(smbus_on_rx_byte(&s, 0x05u) == true);
    smbus_on_start(&s, true);
    assert(smbus_on_rx_byte(&s, 0x91u) == true);
    uint8_t b0 = smbus_on_tx_byte(&s);
    uint8_t b1 = smbus_on_tx_byte(&s);
    uint8_t pec = smbus_on_tx_byte(&s);
    assert(b0 == 0xEFu && b1 == 0xBEu);

    uint8_t exp = 0;
    const uint8_t wire[5] = {0x90u, 0x05u, 0x91u, 0xEFu, 0xBEu};
    for (int i = 0; i < 5; ++i) exp = smbus_crc8(exp, wire[i]);
    assert(pec == exp);

    // Invalid reg >= 16 must NACK and reject subsequent repeated START
    smbus_on_start(&s, false);
    assert(smbus_on_rx_byte(&s, 0x90u) == true);
    assert(smbus_on_rx_byte(&s, 16u) == false);
    smbus_on_start(&s, true);
    assert(smbus_on_rx_byte(&s, 0x91u) == false);
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },
    {
        "id": "A6_c99_nor_flash_kv_gc",
        "track": "c99_firmware_repair",
        "lang": "c",
        "keywords": ["flash_kv_t", "flash_kv_init", "flash_kv_put", "flash_kv_del", "flash_kv_get"],
        "prompt": r"""Fix ALL bugs in this bare-metal NOR-Flash append-only key-value journal (`16` keys `0..15`, two 16-slot ping-pong sectors, erased byte `0xFF`, CRC-8 integrity check, and automatic sector compaction / garbage collection).
Specifications:
- Each slot is 8 bytes: `[magic=0xA5, flags, key, seq_lo, seq_hi, val_lo, val_hi, crc8]`:
  - `flags`: `0x01` = live value (`uint16_t val`), `0x02` = tombstone (deleted key). An erased slot has all 8 bytes `== 0xFF`.
  - `seq`: monotonically increasing `uint16_t` sequence counter (`0, 1, ..., 65535, 0, ...`), compared via signed 16-bit wrap arithmetic `(int16_t)(seq_new - seq_old) > 0`!
  - `crc8` (poly `0x07`, init `0x00`) covers the first 7 bytes `[0..6]`. Corrupt slots (`magic != 0xA5` or bad `crc8` or `key >= 16`) MUST be ignored!
- `flash_kv_get(const flash_kv_t *f, uint8_t key, uint16_t *out_val)`: scans active sector for valid records matching `key`, picks the newest by modular 16-bit `seq`, and returns `0` (writing `*out_val`) if newest is live (`flags == 0x01`), or `-1` if missing or newest is a tombstone (`flags == 0x02`).
- `flash_kv_put(flash_kv_t *f, uint8_t key, uint16_t val)` and `flash_kv_del(flash_kv_t *f, uint8_t key)`:
  - Reject `key >= 16` with `-1`.
  - When the active 16-slot sector is full (`write_idx == 16`), **compact** into the alternate sector (first erasing it to `0xFF`): copy all currently-live keys OTHER than `key` (`k != key`, assigning fresh sequential `next_seq++` values and fresh `crc8`s; deleted/tombstoned keys do not need to be copied), erase the old sector to `0xFF`, switch `active_sec ^= 1`, and then append the new `put` (or `del`) record for `key` so there are at most `15 + 1 = 16` slots used and `put`/`del` for any `key in 0..15` NEVER fails (`returns 0`) even when all 16 keys are live!

Buggy code:
```c
typedef struct {
    uint8_t  sec[2][16][8];
    uint8_t  active_sec;
    uint8_t  write_idx;
    uint16_t next_seq;
} flash_kv_t;

static uint8_t kv_crc8(const uint8_t *p, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c & 0x80u) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
    }
    return c;
}

void flash_kv_init(flash_kv_t *f) {
    memset(f->sec, 0xFF, sizeof(f->sec));
    f->active_sec = 0;
    f->write_idx = 0;
    f->next_seq = 0;
}

int flash_kv_get(const flash_kv_t *f, uint8_t key, uint16_t *out_val) {
    if (key >= 16) return -1;
    bool found = false;
    uint16_t best_seq = 0, best_val = 0;
    uint8_t best_flags = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t *s = f->sec[f->active_sec][i];
        if (s[0] != 0xA5u || s[2] != key) continue;
        uint16_t seq = (uint16_t)(s[3] | (s[4] << 8));
        if (!found || seq > best_seq) {
            found = true;
            best_seq = seq;
            best_flags = s[1];
            best_val = (uint16_t)(s[5] | (s[6] << 8));
        }
    }
    if (!found || best_flags != 1) return -1;
    *out_val = best_val;
    return 0;
}

static int kv_append(flash_kv_t *f, uint8_t flags, uint8_t key, uint16_t val) {
    if (key >= 16) return -1;
    if (f->write_idx >= 16) {
        uint8_t nxt = f->active_sec ^ 1u;
        memset(f->sec[nxt], 0xFF, sizeof(f->sec[nxt]));
        uint8_t w = 0;
        for (uint8_t k = 0; k < 16; ++k) {
            uint16_t v = 0;
            if (flash_kv_get(f, k, &v) == 0) {
                uint8_t *dst = f->sec[nxt][w++];
                uint16_t sq = f->next_seq++;
                dst[0] = 0xA5u; dst[1] = 1; dst[2] = k;
                dst[3] = (uint8_t)sq; dst[4] = (uint8_t)(sq >> 8);
                dst[5] = (uint8_t)v;  dst[6] = (uint8_t)(v >> 8);
                dst[7] = kv_crc8(dst, 7);
            }
        }
        f->active_sec = nxt;
        f->write_idx = w;
    }
    if (f->write_idx >= 16) return -1;
    uint8_t *dst = f->sec[f->active_sec][f->write_idx++];
    uint16_t sq = f->next_seq++;
    dst[0] = 0xA5u; dst[1] = flags; dst[2] = key;
    dst[3] = (uint8_t)sq; dst[4] = (uint8_t)(sq >> 8);
    dst[5] = (uint8_t)val; dst[6] = (uint8_t)(val >> 8);
    dst[7] = kv_crc8(dst, 7);
    return 0;
}

int flash_kv_put(flash_kv_t *f, uint8_t key, uint16_t val) { return kv_append(f, 1, key, val); }
int flash_kv_del(flash_kv_t *f, uint8_t key) { return kv_append(f, 2, key, 0); }
```
Return ONLY the corrected C99 code inside a single ```c``` block (no `main`).""",
        "oracle": r"""
typedef struct {
    uint8_t  sec[2][16][8];
    uint8_t  active_sec;
    uint8_t  write_idx;
    uint16_t next_seq;
} flash_kv_t;

static uint8_t kv_crc8(const uint8_t *p, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c & 0x80u) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
    }
    return c;
}

void flash_kv_init(flash_kv_t *f) {
    memset(f->sec, 0xFF, sizeof(f->sec));
    f->active_sec = 0;
    f->write_idx = 0;
    f->next_seq = 0;
}

int flash_kv_get(const flash_kv_t *f, uint8_t key, uint16_t *out_val) {
    if (key >= 16 || !out_val) return -1;
    bool found = false;
    uint16_t best_seq = 0, best_val = 0;
    uint8_t best_flags = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t *s = f->sec[f->active_sec][i];
        if (s[0] != 0xA5u || s[2] != key) continue;
        if (s[1] != 1u && s[1] != 2u) continue;
        if (kv_crc8(s, 7) != s[7]) continue;
        uint16_t seq = (uint16_t)((uint16_t)s[3] | ((uint16_t)s[4] << 8));
        if (!found || (int16_t)(seq - best_seq) > 0) {
            found = true;
            best_seq = seq;
            best_flags = s[1];
            best_val = (uint16_t)((uint16_t)s[5] | ((uint16_t)s[6] << 8));
        }
    }
    if (!found || best_flags != 1u) return -1;
    *out_val = best_val;
    return 0;
}

static void kv_write_slot(uint8_t dst[8], uint8_t flags, uint8_t key, uint16_t sq, uint16_t val) {
    dst[0] = 0xA5u;
    dst[1] = flags;
    dst[2] = key;
    dst[3] = (uint8_t)(sq & 0xFFu);
    dst[4] = (uint8_t)(sq >> 8);
    dst[5] = (uint8_t)(val & 0xFFu);
    dst[6] = (uint8_t)(val >> 8);
    dst[7] = kv_crc8(dst, 7);
}

static int kv_append(flash_kv_t *f, uint8_t flags, uint8_t key, uint16_t val) {
    if (key >= 16) return -1;
    if (f->write_idx >= 16) {
        uint8_t old_sec = f->active_sec;
        uint8_t nxt = old_sec ^ 1u;
        memset(f->sec[nxt], 0xFF, sizeof(f->sec[nxt]));
        uint8_t w = 0;
        for (uint8_t k = 0; k < 16; ++k) {
            if (k == key) continue;
            uint16_t v = 0;
            if (flash_kv_get(f, k, &v) == 0) {
                kv_write_slot(f->sec[nxt][w++], 1u, k, f->next_seq++, v);
            }
        }
        memset(f->sec[old_sec], 0xFF, sizeof(f->sec[old_sec]));
        f->active_sec = nxt;
        f->write_idx = w;
    }
    kv_write_slot(f->sec[f->active_sec][f->write_idx++], flags, key, f->next_seq++, val);
    return 0;
}

int flash_kv_put(flash_kv_t *f, uint8_t key, uint16_t val) { return kv_append(f, 1u, key, val); }
int flash_kv_del(flash_kv_t *f, uint8_t key) { return kv_append(f, 2u, key, 0); }
""",
        "test": r"""
int main(void) {
    flash_kv_t f;
    flash_kv_init(&f);
    f.next_seq = 0xFFFDu; // Force uint16_t sequence wrap right in the middle!

    uint16_t v = 0;
    // Populate ALL 16 keys (0..15) AND overwrite them across multiple compactions!
    for (int round = 0; round < 5; ++round) {
        for (uint8_t k = 0; k < 16; ++k) {
            assert(flash_kv_put(&f, k, (uint16_t)(round * 100 + k)) == 0);
        }
        for (uint8_t k = 0; k < 16; ++k) {
            assert(flash_kv_get(&f, k, &v) == 0);
            assert(v == (uint16_t)(round * 100 + k));
        }
    }
    // Free up 3 keys via delete + compaction, then write two updates to key 3 in the SAME sector and corrupt the newest!
    assert(flash_kv_del(&f, 12) == 0);
    assert(flash_kv_del(&f, 13) == 0);
    assert(flash_kv_del(&f, 14) == 0);
    assert(flash_kv_put(&f, 3, 0x1234u) == 0);
    assert(flash_kv_put(&f, 3, 0x7777u) == 0);
    uint8_t bad_idx = (uint8_t)(f.write_idx - 1u);
    f.sec[f.active_sec][bad_idx][5] ^= 0x01u; // corrupt byte without updating CRC!
    // Must ignore corrupted newest slot and fall back to 0x1234u!
    assert(flash_kv_get(&f, 3, &v) == 0 && v == 0x1234u);

    // Delete when all 16 keys exist
    assert(flash_kv_del(&f, 7) == 0);
    assert(flash_kv_get(&f, 7, &v) == -1);
    assert(flash_kv_put(&f, 7, 9999u) == 0);
    assert(flash_kv_get(&f, 7, &v) == 0 && v == 9999u);
    printf("HARNESS_PASS\n");
    return 0;
}
""",
    },

    # =========================================================================
    # TRACK B: 6 Hard Multi-Constraint Algorithmic & Data-Structure Tasks (Py3)
    # =========================================================================
    {
        "id": "B1_py_min_cost_circulation_lower_bounds",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["min_cost_circulation"],
        "prompt": (
            "Write a Python function `min_cost_circulation(n: int, edges: list[tuple[int, int, int, int, int]]) -> int | None` "
            "for a directed graph on nodes `0..n-1`, where each edge is `(u, v, lower, upper, cost)` with `0 <= lower <= upper` and "
            "integer `cost` (which MAY BE NEGATIVE, zero, or positive; parallel edges and self-loops may exist). "
            "A valid circulation assigns an integer flow `f_e` to every edge such that `lower_e <= f_e <= upper_e` and for every node, "
            "total incoming flow equals total outgoing flow. Return the minimum possible total cost `sum(f_e * cost_e)`, or `None` "
            "if no feasible circulation exists. Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
from collections import deque

def min_cost_circulation(n: int, edges: list[tuple[int, int, int, int, int]]) -> int | None:
    if n <= 0 or not edges:
        return 0
    base_cost = 0
    balance = [0] * n
    adj: list[list[list[int]]] = [[] for _ in range(n + 2)]

    def add_edge(u: int, v: int, cap: int, cost: int) -> None:
        if cap <= 0:
            return
        fwd = [v, cap, cost, len(adj[v])]
        rev = [u, 0, -cost, len(adj[u])]
        adj[u].append(fwd)
        adj[v].append(rev)

    for u, v, lo, hi, cost in edges:
        if lo > hi:
            return None
        if cost >= 0:
            base_cost += lo * cost
            balance[u] -= lo
            balance[v] += lo
            add_edge(u, v, hi - lo, cost)
        else:
            # Pre-saturate negative-cost edge to upper bound so residual graph has only non-negative costs!
            base_cost += hi * cost
            balance[u] -= hi
            balance[v] += hi
            add_edge(v, u, hi - lo, -cost)

    src, snk = n, n + 1
    need = 0
    for i in range(n):
        if balance[i] > 0:
            add_edge(src, i, balance[i], 0)
            need += balance[i]
        elif balance[i] < 0:
            add_edge(i, snk, -balance[i], 0)

    flow = 0
    total_cost = base_cost
    V = n + 2
    INF = 10**18
    while flow < need:
        dist = [INF] * V
        in_q = [False] * V
        pv_v = [-1] * V
        pv_e = [-1] * V
        dist[src] = 0
        q = deque([src])
        in_q[src] = True
        while q:
            u = q.popleft()
            in_q[u] = False
            du = dist[u]
            for ei, e in enumerate(adj[u]):
                v, cap, w, _ = e
                if cap > 0 and du + w < dist[v]:
                    dist[v] = du + w
                    pv_v[v] = u
                    pv_e[v] = ei
                    if not in_q[v]:
                        q.append(v)
                        in_q[v] = True
        if dist[snk] == INF:
            return None
        push = need - flow
        cur = snk
        while cur != src:
            pu, pe = pv_v[cur], pv_e[cur]
            push = min(push, adj[pu][pe][1])
            cur = pu
        cur = snk
        while cur != src:
            pu, pe = pv_v[cur], pv_e[cur]
            rev_idx = adj[pu][pe][3]
            adj[pu][pe][1] -= push
            adj[cur][rev_idx][1] += push
            cur = pu
        flow += push
        total_cost += push * dist[snk]
    return total_cost
""",
        "test": r"""
# 1. Negative cycle optional gain + mandatory positive lower bound
edges1 = [
    (0, 1, 2, 5, 4),
    (1, 2, 1, 5, -10),
    (2, 0, 0, 4, 3),
    (1, 0, 0, 3, 1),
]
# Optimal: f(1->2)=4, f(2->0)=4, then at 0 out=f(0->1)=4, at 1 in=4 out=f(1->2)+f(1->0)=4+0 -> cost = 4*4 + 4*(-10) + 4*3 = 16 - 40 + 12 = -12!
assert min_cost_circulation(3, edges1) == -12

# 2. Infeasible lower bounds
assert min_cost_circulation(2, [(0, 1, 3, 5, 1), (1, 0, 0, 2, 1)]) is None

# 3. Negative self-loop + disconnected zero flow
assert min_cost_circulation(3, [(1, 1, 1, 4, -5), (0, 2, 0, 3, 7)]) == -20
assert min_cost_circulation(2, []) == 0
""",
    },
    {
        "id": "B2_py_aho_corasick_forbidden_matrix_exp",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["count_safe_strings"],
        "prompt": (
            "Write a Python function `count_safe_strings(length: int, forbidden: list[str]) -> int` returning the number of strings "
            "of exact length `length` (`0 <= length <= 10**15`) over the 4-letter alphabet `'a', 'b', 'c', 'd'` that do NOT contain "
            "any string in `forbidden` as a contiguous substring, modulo `1_000_000_007` (`1 <= sum(len(p) for p in forbidden) <= 60`, "
            "all patterns non-empty over `'a'..'d'`). Note: a forbidden pattern may be a substring of another or match via suffix links! "
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
from collections import deque

MOD = 1_000_000_007

def count_safe_strings(length: int, forbidden: list[str]) -> int:
    if any(p == "" for p in forbidden):
        return 0
    if length == 0:
        return 1
    ALPHA = "abcd"
    nxt = [[-1] * 4]
    bad = [False]
    for pat in forbidden:
        u = 0
        for ch in pat:
            c = ALPHA.index(ch)
            if nxt[u][c] == -1:
                nxt[u][c] = len(nxt)
                nxt.append([-1] * 4)
                bad.append(False)
            u = nxt[u][c]
        bad[u] = True

    fail = [0] * len(nxt)
    q = deque()
    for c in range(4):
        v = nxt[0][c]
        if v != -1:
            q.append(v)
        else:
            nxt[0][c] = 0
    while q:
        u = q.popleft()
        bad[u] = bad[u] or bad[fail[u]]
        for c in range(4):
            v = nxt[u][c]
            if v != -1:
                fail[v] = nxt[fail[u]][c]
                bad[v] = bad[v] or bad[fail[v]]
                q.append(v)
            else:
                nxt[u][c] = nxt[fail[u]][c]

    if bad[0]:
        return 0
    alive = [i for i in range(len(nxt)) if not bad[i]]
    idx_map = {s: idx for idx, s in enumerate(alive)}
    m = len(alive)
    mat = [[0] * m for _ in range(m)]
    for s in alive:
        i = idx_map[s]
        for c in range(4):
            ns = nxt[s][c]
            if not bad[ns]:
                mat[i][idx_map[ns]] = (mat[i][idx_map[ns]] + 1) % MOD

    def mat_mul(A, B):
        C = [[0] * m for _ in range(m)]
        for i in range(m):
            Ai = A[i]
            Ci = C[i]
            for k in range(m):
                aik = Ai[k]
                if aik:
                    Bk = B[k]
                    for j in range(m):
                        Ci[j] = (Ci[j] + aik * Bk[j]) % MOD
        return C

    vec = [0] * m
    vec[idx_map[0]] = 1

    def vec_mul(v, M):
        out = [0] * m
        for k, vk in enumerate(v):
            if vk:
                Mk = M[k]
                for j in range(m):
                    out[j] = (out[j] + vk * Mk[j]) % MOD
        return out

    e = length
    base = mat
    while e > 0:
        if e & 1:
            vec = vec_mul(vec, base)
        e >>= 1
        if e:
            base = mat_mul(base, base)
    return sum(vec) % MOD
""",
        "test": r"""
import itertools

# Brute-force oracle check for N=0..7 with overlapping suffix-embedded patterns!
pats = ["aba", "b", "cd"]  # 'b' is inside 'aba' -> suffix-link bad propagation test!
for L in range(8):
    bf = sum(
        1 for tup in itertools.product("abcd", repeat=L)
        if not any(p in "".join(tup) for p in pats)
    )
    assert count_safe_strings(L, pats) == bf, f"L={L}"

pats2 = ["ab", "bc", "ca", "dd"]
for L in range(8):
    bf = sum(
        1 for tup in itertools.product("abcd", repeat=L)
        if not any(p in "".join(tup) for p in pats2)
    )
    assert count_safe_strings(L, pats2) == bf, f"L={L}"

# Huge exponent 10^15 check (no forbidden patterns of 'a' if forbidden=['b','c','d'] -> 1)
assert count_safe_strings(10**15, ["b", "c", "d"]) == 1
assert count_safe_strings(10**12, ["aa", "bb", "cc", "dd"]) == (4 * pow(3, 10**12 - 1, 1_000_000_007)) % 1_000_000_007
""",
    },
    {
        "id": "B3_py_affine_sum_squares_segtree",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["AffineMomentSegTree"],
        "prompt": (
            "Write a Python class `AffineMomentSegTree` initialized with `AffineMomentSegTree(vals: list[int], mod: int = 998244353)` "
            "(0-indexed array of length `n >= 1`) supporting in `O(log n)` time per operation:\n"
            "- `range_affine(l: int, r: int, mul: int, add: int) -> None`: for every `i` in `l <= i <= r`, sets `a[i] = (mul * a[i] + add) % mod`.\n"
            "- `range_moments(l: int, r: int) -> tuple[int, int]`: returns `(sum(a[i]) % mod, sum(a[i] * a[i]) % mod)` over `l <= i <= r`.\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
class AffineMomentSegTree:
    def __init__(self, vals: list[int], mod: int = 998244353):
        self.n = len(vals)
        self.mod = mod
        sz = 4 * max(1, self.n)
        self.s1 = [0] * sz
        self.s2 = [0] * sz
        self.lm = [1] * sz
        self.la = [0] * sz
        self._build(1, 0, self.n - 1, vals)

    def _build(self, idx: int, l: int, r: int, vals: list[int]) -> None:
        if l == r:
            v = vals[l] % self.mod
            self.s1[idx] = v
            self.s2[idx] = (v * v) % self.mod
            return
        mid = (l + r) >> 1
        self._build(idx << 1, l, mid, vals)
        self._build(idx << 1 | 1, mid + 1, r, vals)
        self._pull(idx)

    def _pull(self, idx: int) -> None:
        M = self.mod
        lc, rc = idx << 1, idx << 1 | 1
        self.s1[idx] = (self.s1[lc] + self.s1[rc]) % M
        self.s2[idx] = (self.s2[lc] + self.s2[rc]) % M

    def _apply(self, idx: int, length: int, mul: int, add: int) -> None:
        M = self.mod
        mul %= M
        add %= M
        old1 = self.s1[idx]
        old2 = self.s2[idx]
        self.s2[idx] = (mul * mul % M * old2 + 2 * mul * add % M * old1 + length * (add * add % M)) % M
        self.s1[idx] = (mul * old1 + length * add) % M
        self.lm[idx] = (self.lm[idx] * mul) % M
        self.la[idx] = (self.la[idx] * mul + add) % M

    def _push(self, idx: int, l: int, r: int) -> None:
        if self.lm[idx] != 1 or self.la[idx] != 0:
            mid = (l + r) >> 1
            self._apply(idx << 1, mid - l + 1, self.lm[idx], self.la[idx])
            self._apply(idx << 1 | 1, r - mid, self.lm[idx], self.la[idx])
            self.lm[idx] = 1
            self.la[idx] = 0

    def range_affine(self, l: int, r: int, mul: int, add: int) -> None:
        self._upd(1, 0, self.n - 1, l, r, mul, add)

    def _upd(self, idx: int, l: int, r: int, ql: int, qr: int, mul: int, add: int) -> None:
        if ql <= l and r <= qr:
            self._apply(idx, r - l + 1, mul, add)
            return
        self._push(idx, l, r)
        mid = (l + r) >> 1
        if ql <= mid:
            self._upd(idx << 1, l, mid, ql, qr, mul, add)
        if qr > mid:
            self._upd(idx << 1 | 1, mid + 1, r, ql, qr, mul, add)
        self._pull(idx)

    def range_moments(self, l: int, r: int) -> tuple[int, int]:
        return self._qry(1, 0, self.n - 1, l, r)

    def _qry(self, idx: int, l: int, r: int, ql: int, qr: int) -> tuple[int, int]:
        if ql <= l and r <= qr:
            return self.s1[idx], self.s2[idx]
        self._push(idx, l, r)
        mid = (l + r) >> 1
        a1 = a2 = 0
        if ql <= mid:
            b1, b2 = self._qry(idx << 1, l, mid, ql, qr)
            a1 = (a1 + b1) % self.mod
            a2 = (a2 + b2) % self.mod
        if qr > mid:
            b1, b2 = self._qry(idx << 1 | 1, mid + 1, r, ql, qr)
            a1 = (a1 + b1) % self.mod
            a2 = (a2 + b2) % self.mod
        return a1, a2
""",
        "test": r"""
import random
rng = random.Random(42)
MOD = 998244353
n = 65
arr = [rng.randint(-50, 50) % MOD for _ in range(n)]
st = AffineMomentSegTree(list(arr), MOD)
for step in range(250):
    l = rng.randint(0, n - 1)
    r = rng.randint(l, n - 1)
    if step % 2 == 0:
        mul = rng.choice([0, 1, 2, 7, MOD - 3, rng.randint(0, 1000)])
        add = rng.randint(0, 1000)
        st.range_affine(l, r, mul, add)
        for i in range(l, r + 1):
            arr[i] = (mul * arr[i] + add) % MOD
    else:
        exp1 = sum(arr[l:r+1]) % MOD
        exp2 = sum((x * x) % MOD for x in arr[l:r+1]) % MOD
        assert st.range_moments(l, r) == (exp1, exp2)
""",
    },
    {
        "id": "B4_py_2sat_lex_smallest",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["lex_smallest_2sat"],
        "prompt": (
            "Write a Python function `lex_smallest_2sat(n: int, clauses: list[tuple[int, int]]) -> list[bool] | None` "
            "for `n` boolean variables `x_0, ..., x_{n-1}` (`False < True` lexicographically, comparing `x_0` first, then `x_1`, etc.). "
            "Each clause `(lit1, lit2)` is a disjunction `(lit1 OR lit2)` using 1-based signed literals: `+k` means `x_{k-1} is True`, "
            "and `-k` means `x_{k-1} is False` (`1 <= abs(lit) <= n`). Return the **lexicographically smallest** satisfying assignment "
            "`[x_0, ..., x_{n-1}]` (preferring `False` over `True` at the earliest index possible), or `None` if unsatisfiable (`n <= 400`, "
            "`len(clauses) <= 1500`). Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
def lex_smallest_2sat(n: int, clauses: list[tuple[int, int]]) -> list[bool] | None:
    if n == 0:
        return []
    # Node 2*i = False, 2*i+1 = True
    def lit_node(lit: int) -> int:
        v = abs(lit) - 1
        return (2 * v + 1) if lit > 0 else (2 * v)

    adj: list[list[int]] = [[] for _ in range(2 * n)]
    for a, b in clauses:
        na, nb = lit_node(a), lit_node(b)
        adj[na ^ 1].append(nb)
        adj[nb ^ 1].append(na)

    state = [-1] * n  # -1 unset, 0 False, 1 True

    def try_propagate(start_node: int) -> list[int] | None:
        assigned: list[int] = []
        stack = [start_node]
        while stack:
            u = stack.pop()
            var, val = u >> 1, u & 1
            if state[var] != -1:
                if state[var] != val:
                    for rv in assigned:
                        state[rv] = -1
                    return None
                continue
            state[var] = val
            assigned.append(var)
            for v in adj[u]:
                stack.append(v)
        return assigned

    # First verify overall 2-SAT satisfiability via Tarjan SCC?
    # Wait: in 2-SAT, greedy unit-propagation trial with rollback IS exact ONLY if overall formula remains satisfiable?
    # NO! Setting x_0=False might leave no immediate conflict among implications of ~x_0, while remaining unset clauses have an UNSAT core!
    # Wait: an UNSAT core independent of x_0 makes the WHOLE formula UNSAT, OR what if ~x_0 implies y and z, and (y -> ~y) is already caught by transitive reachability!
    # Let's prove it: in 2-SAT, after propagating ALL transitive implications of `x_i = val` (so no implied literal triggers ~itself, and no implied pair contradicts), can the residual 2-CNF over unassigned variables become UNSAT if the original 2-CNF was SAT?
    # Suppose residual has a cycle u -> ... -> ~u -> ... -> u among unassigned variables. Since NO literal in the residual has an outgoing edge into FALSIFIED literals (contrapositive of forward propagation from TRUE literals!), that exact cycle u -> ... -> ~u -> ... -> u ALREADY EXISTED in the original implication graph before setting x_i = val!
    # Therefore, checking baseline Tarjan SCC ONCE up front + transitive forward propagation with rollback IS 100% exact for 2-SAT!
    idx = 0
    dfn = [-1] * (2 * n)
    low = [0] * (2 * n)
    comp = [-1] * (2 * n)
    on_st = [False] * (2 * n)
    st: list[int] = []
    cid = 0

    import sys
    sys.setrecursionlimit(max(10000, 4 * n + 100))

    def dfs(u: int) -> None:
        nonlocal idx, cid
        dfn[u] = low[u] = idx
        idx += 1
        st.append(u)
        on_st[u] = True
        for v in adj[u]:
            if dfn[v] == -1:
                dfs(v)
                if low[v] < low[u]:
                    low[u] = low[v]
            elif on_st[v] and dfn[v] < low[u]:
                low[u] = dfn[v]
        if low[u] == dfn[u]:
            while True:
                w = st.pop()
                on_st[w] = False
                comp[w] = cid
                if w == u:
                    break
            cid += 1

    for u in range(2 * n):
        if dfn[u] == -1:
            dfs(u)
    for i in range(n):
        if comp[2 * i] == comp[2 * i + 1]:
            return None

    for i in range(n):
        if state[i] != -1:
            continue
        if try_propagate(2 * i) is None:
            ok = try_propagate(2 * i + 1)
            if ok is None:
                return None
    return [bool(x) for x in state]
""",
        "test": r"""
import itertools, random

def bf_lex_2sat(n, clauses):
    for bits in itertools.product([False, True], repeat=n):
        ok = True
        for a, b in clauses:
            va = bits[abs(a)-1] if a > 0 else (not bits[abs(a)-1])
            vb = bits[abs(b)-1] if b > 0 else (not bits[abs(b)-1])
            if not (va or vb):
                ok = False
                break
        if ok:
            return list(bits)
    return None

rng = random.Random(12345)
for trial in range(120):
    n = rng.randint(1, 9)
    m = rng.randint(0, 22)
    clauses = []
    for _ in range(m):
        a = rng.randint(1, n) * rng.choice([-1, 1])
        b = rng.randint(1, n) * rng.choice([-1, 1])
        clauses.append((a, b))
    assert lex_smallest_2sat(n, clauses) == bf_lex_2sat(n, clauses), f"failed trial {trial}"

# Specific trap: x0=False looks locally ok one hop, but triggers chain x0=F -> x1=T -> x2=F -> x1=F (must pick x0=True!), PLUS later UNSAT core test
assert lex_smallest_2sat(3, [(1, 2), (-2, -3), (1, 3)]) == [True, False, False]
assert bf_lex_2sat(3, [(1, 2), (-2, -3), (1, 3)]) == [True, False, False]
assert lex_smallest_2sat(3, [(1, 2), (-2, -3), (1, 3), (3, 3), (-3, -3)]) is None
""",
    },
    {
        "id": "B5_py_restricted_lichao_segtree",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["RestrictedLiChao"],
        "prompt": (
            "Write a Python class `RestrictedLiChao` initialized with `RestrictedLiChao(x_min: int, x_max: int)` (`-100_000 <= x_min <= x_max <= 100_000`) "
            "supporting online piecewise linear segment insertions and minimum queries at integer coordinates:\n"
            "- `add_segment(m: int, b: int, xl: int, xr: int) -> None`: inserts the closed line segment `y = m * x + b` active ONLY on integers `max(x_min, xl) <= x <= min(x_max, xr)` (ignored if empty).\n"
            "- `query_min(x: int) -> int | None`: returns the minimum `m * x + b` over all inserted segments covering integer `x` (`x_min <= x <= x_max`), or `None` if no segment covers `x`.\n"
            "Both operations must run in `O(log^2(x_max - x_min + 1))` time. Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
INF = 10**30

class RestrictedLiChao:
    def __init__(self, x_min: int, x_max: int):
        self.x_min = x_min
        self.x_max = x_max
        n = x_max - x_min + 1
        self.line_m = [0] * (4 * max(1, n))
        self.line_b = [INF] * (4 * max(1, n))

    @staticmethod
    def _eval(m: int, b: int, x: int) -> int:
        return INF if b == INF else m * x + b

    def _insert_line(self, idx: int, l: int, r: int, m: int, b: int) -> None:
        mid = (l + r) >> 1
        cur_m, cur_b = self.line_m[idx], self.line_b[idx]
        if cur_b == INF:
            self.line_m[idx], self.line_b[idx] = m, b
            return
        left_better = (m * l + b) < (cur_m * l + cur_b)
        mid_better = (m * mid + b) < (cur_m * mid + cur_b)
        if mid_better:
            self.line_m[idx], self.line_b[idx] = m, b
            m, b = cur_m, cur_b
            cur_m, cur_b = self.line_m[idx], self.line_b[idx]
            left_better = not left_better
        if l == r:
            return
        if left_better:
            self._insert_line(idx << 1, l, mid, m, b)
        else:
            if (m * r + b) < (cur_m * r + cur_b):
                self._insert_line(idx << 1 | 1, mid + 1, r, m, b)

    def _add_seg(self, idx: int, l: int, r: int, ql: int, qr: int, m: int, b: int) -> None:
        if ql <= l and r <= qr:
            self._insert_line(idx, l, r, m, b)
            return
        mid = (l + r) >> 1
        if ql <= mid:
            self._add_seg(idx << 1, l, mid, ql, qr, m, b)
        if qr > mid:
            self._add_seg(idx << 1 | 1, mid + 1, r, ql, qr, m, b)

    def add_segment(self, m: int, b: int, xl: int, xr: int) -> None:
        ql = max(self.x_min, xl)
        qr = min(self.x_max, xr)
        if ql > qr:
            return
        self._add_seg(1, self.x_min, self.x_max, ql, qr, m, b)

    def query_min(self, x: int) -> int | None:
        idx, l, r = 1, self.x_min, self.x_max
        ans = INF
        while True:
            if self.line_b[idx] != INF:
                v = self.line_m[idx] * x + self.line_b[idx]
                if v < ans:
                    ans = v
            if l == r:
                break
            mid = (l + r) >> 1
            if x <= mid:
                idx = idx << 1
                r = mid
            else:
                idx = idx << 1 | 1
                l = mid + 1
        return None if ans == INF else ans
""",
        "test": r"""
import random
rng = random.Random(777)
lc = RestrictedLiChao(-200, 200)
segs = []
for step in range(300):
    if step % 3 != 2:
        m = rng.randint(-50, 50)
        b = rng.randint(-5000, 5000)
        x1 = rng.randint(-250, 250)
        x2 = rng.randint(-250, 250)
        if x1 > x2:
            x1, x2 = x2, x1
        lc.add_segment(m, b, x1, x2)
        segs.append((m, b, x1, x2))
    else:
        qx = rng.randint(-200, 200)
        cands = [m * qx + b for (m, b, l, r) in segs if l <= qx <= r]
        exp = min(cands) if cands else None
        assert lc.query_min(qx) == exp, f"x={qx}: got {lc.query_min(qx)} != {exp}"
""",
    },
    {
        "id": "B6_py_weighted_cfg_nullable_cycles",
        "track": "hard_algorithms",
        "lang": "python",
        "keywords": ["min_cfg_derivation_cost"],
        "prompt": (
            "Write a Python function `min_cfg_derivation_cost(start: str, rules: list[tuple[str, tuple[str, ...], int]], target: str) -> int` "
            "computing the minimum total rule cost to derive the string `target` (`0 <= len(target) <= 35`, lowercase ASCII letters) "
            "from non-terminal `start` in a general weighted Context-Free Grammar.\n"
            "- Non-terminals are uppercase strings (e.g. `'S'`, `'EXPR'`); terminals are single lowercase characters `'a'..'z'`.\n"
            "- Each rule `(lhs, rhs_tuple, cost)` has `cost >= 0`, and `rhs_tuple` may have ANY length `0 <= len(rhs_tuple) <= 5` "
            "(including epsilon rules `()` with `cost >= 0`, unit rules `('B',)` that may form 0-cost unit cycles `A -> B -> A`, "
            "and mixed terminals/non-terminals like `('(', 'S', ')')` — using lowercase letters like `('a', 'S', 'b')`).\n"
            "- Return the minimum sum of rule costs over all valid parse trees yielding `target`, or `-1` if `target` cannot be derived.\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
import heapq

def min_cfg_derivation_cost(start: str, rules: list[tuple[str, tuple[str, ...], int]], target: str) -> int:
    n = len(target)
    INF = 10**18
    nts = {start}
    for lhs, rhs, _ in rules:
        nts.add(lhs)
        for sym in rhs:
            if sym.isupper():
                nts.add(sym)

    # Binarize / Earley-item Dijkstra over spans [i, j]:
    # Item = (rule_idx, dot) over span [i, j] with min cost, plus completed symbol best[(sym, i, j)].
    # For fixed span length L = 0 .. n, runs Dijkstra to relax arbitrary epsilon insertions AND 0-cost unit cycles!
    best_sym: dict[tuple[str, int, int], int] = {}
    for idx, ch in enumerate(target):
        best_sym[(ch, idx, idx + 1)] = 0

    rules_by_first: dict[str, list[tuple[int, int]]] = {}
    zero_rhs_rules: list[int] = []
    for r_i, (lhs, rhs, cost) in enumerate(rules):
        if len(rhs) == 0:
            zero_rhs_rules.append(r_i)
        else:
            for dot in range(len(rhs)):
                rules_by_first.setdefault(rhs[dot], []).append((r_i, dot))

    for span_len in range(0, n + 1):
        for i in range(0, n - span_len + 1):
            j = i + span_len
            # State in Dijkstra for fixed [i, j]? Wait: an item (r_i, dot) spanning [i, k] can advance with sym spanning [k, j]!
            # So we maintain best_item[(r_i, dot, i, j)] globally across increasing span_len!
            pass

    # Clean global span-length DP + Dijkstra per span [i, j]:
    best_item: dict[tuple[int, int, int, int], int] = {}
    # Seed dot=0 items at empty spans [i, i]
    for i in range(n + 1):
        for r_i, (lhs, rhs, cost) in enumerate(rules):
            key = (r_i, 0, i, i)
            if cost < best_item.get(key, INF):
                best_item[key] = cost

    for span_len in range(0, n + 1):
        for i in range(0, n - span_len + 1):
            j = i + span_len
            pq: list[tuple[int, int, Any]] = []
            # 1) Seed any already-known terminal on [i, j] (when span_len == 1)
            if span_len == 1:
                ch = target[i]
                pq.append((0, 0, ch))
            # 2) Combine prefix items (r_i, dot, i, k) with strictly shorter symbols (sym, k, j) for i < k < j (or k == i only when span_len == 0 handled inside Dijkstra!)
            for r_i, (lhs, rhs, r_cost) in enumerate(rules):
                m = len(rhs)
                if span_len == 0 and m == 0:
                    c0 = best_item[(r_i, 0, i, i)]
                    pq.append((c0, 1, (r_i, 0)))
                for dot in range(m):
                    sym = rhs[dot]
                    # Split k in [i .. j-1] when k > i (so [i, k] has len < span_len and [k, j] has len < span_len!)
                    for k in range(i + 1, j):
                        c_pref = best_item.get((r_i, dot, i, k), INF)
                        if c_pref == INF:
                            continue
                        c_sym = best_sym.get((sym, k, j), INF)
                        if c_sym == INF:
                            continue
                        nc = c_pref + c_sym
                        ik = (r_i, dot + 1, i, j)
                        if nc < best_item.get(ik, INF):
                            best_item[ik] = nc
                            pq.append((nc, 1, (r_i, dot + 1)))

            # Now run Dijkstra on span [i, j] to close under:
            # - completed items (r_i, len(rhs), i, j) -> symbol (lhs, i, j)
            # - symbol (sym, i, j) advancing items (r_i, dot, i, i) -> (r_i, dot+1, i, j) (i.e. k == i)
            # - symbol (sym, j, j) (nullable suffix of length 0!) advancing items (r_i, dot, i, j) -> (r_i, dot+1, i, j) (when span_len > 0)
            heapq.heapify(pq)
            while pq:
                d, kind, payload = heapq.heappop(pq)
                if kind == 0:
                    sym = payload
                    if d > best_sym.get((sym, i, j), INF):
                        continue
                    # Advance items starting at k == i: (r_i, dot, i, i) + (sym, i, j) -> (r_i, dot+1, i, j)
                    for r_i, dot in rules_by_first.get(sym, []):
                        c_pref = best_item.get((r_i, dot, i, i), INF)
                        if c_pref < INF:
                            nc = c_pref + d
                            ik = (r_i, dot + 1, i, j)
                            if nc < best_item.get(ik, INF):
                                best_item[ik] = nc
                                heapq.heappush(pq, (nc, 1, (r_i, dot + 1)))
                else:
                    r_i, dot = payload
                    if d > best_item.get((r_i, dot, i, j), INF):
                        continue
                    lhs, rhs, _ = rules[r_i]
                    if dot == len(rhs):
                        sk = (lhs, i, j)
                        if d < best_sym.get(sk, INF):
                            best_sym[sk] = d
                            heapq.heappush(pq, (d, 0, lhs))
                    else:
                        # Can advance immediately using an already-computed nullable symbol (next_sym, j, j) if span_len > 0 (or already known on [i,i] when span_len == 0)!
                        nxt_sym = rhs[dot]
                        c_null = best_sym.get((nxt_sym, j, j), INF)
                        if c_null < INF:
                            nc = d + c_null
                            ik = (r_i, dot + 1, i, j)
                            if nc < best_item.get(ik, INF):
                                best_item[ik] = nc
                                heapq.heappush(pq, (nc, 1, (r_i, dot + 1)))

    ans = best_sym.get((start, 0, n), INF)
    return -1 if ans >= INF else ans
""",
        "test": r"""
# 1. Nullable non-terminals + 0-cost unit cycle S -> A -> B -> S + ambiguous weighted derivations
rules = [
    ("S", ("A",), 0),
    ("A", ("B",), 0),
    ("B", ("S",), 0),
    ("S", ("S", "S"), 2),
    ("B", ("a", "S", "b"), 5),
    ("A", ("a", "b"), 9),
    ("S", (), 3),
]
# Empty string: S -> () cost 3
assert min_cfg_derivation_cost("S", rules, "") == 3
# "ab": either S->A->ab (0+9=9) OR S->A->B->a S b -> a () b (0+0+5+3 = 8) -> min is 8!
assert min_cfg_derivation_cost("S", rules, "ab") == 8
# "abab": S -> S S (2) + 8 + 8 = 18
assert min_cfg_derivation_cost("S", rules, "abab") == 18
# "aabb": B -> a S b (5) + 8 = 13
assert min_cfg_derivation_cost("S", rules, "aabb") == 13
assert min_cfg_derivation_cost("S", rules, "aba") == -1
""",
    },

    # =========================================================================
    # TRACK C: 6 Hardware / Silicon / Bus / Sensor Fusion / ECC Simulators
    # =========================================================================
    {
        "id": "C1_hw_axi4_burst_4kb_splitter",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["split_axi4_write"],
        "prompt": (
            "Write a Python function `split_axi4_write(addr: int, length_bytes: int, bus_width_bytes: int) -> list[dict]` "
            "that splits a contiguous memory write `[addr, addr + length_bytes)` (`length_bytes > 0`, `bus_width_bytes` in `{4, 8, 16, 32}`) "
            "into the **minimum number of legal AXI4 `INCR` burst transactions** in ascending address order.\n"
            "AXI4 legality rules:\n"
            "1. Every burst uses full-bus `AWSIZE` (`beat_size = bus_width_bytes`). For an unaligned start address `a`, AXI4 `INCR` aligns subsequent beats to `bus_width_bytes`: beat `0` covers `[aligned_a, aligned_a + bus_width_bytes)` with byte-lane `wstrb` integer bitmask enabling ONLY bytes within `[addr, addr + length_bytes)` (bit `b` corresponds to `aligned_a + b`), and beat `k >= 1` starts at `aligned_a + k * bus_width_bytes`.\n"
            "2. **4KB Boundary Rule**: No burst may cross a `4096`-byte (`0x1000`) address boundary (every beat's `[aligned_beat_addr, aligned_beat_addr + bus_width_bytes - 1]` in the burst must share the same `addr // 4096` page).\n"
            "3. **Max Burst Length**: At most `256` beats per AXI4 burst (`1 <= num_beats <= 256`, so `awlen = num_beats - 1` is in `0..255`).\n"
            "4. `awaddr` of the first burst is the exact unaligned `addr` (and for subsequent split bursts, the exact byte start of that burst, which will be `bus_width_bytes`-aligned).\n"
            "Each returned dict must have keys: `'awaddr': int`, `'awlen': int` (`0..255`), `'wstrb': list[int]` (list of `awlen + 1` positive integer bitmasks, each `< (1 << bus_width_bytes)`).\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
def split_axi4_write(addr: int, length_bytes: int, bus_width_bytes: int) -> list[dict]:
    if length_bytes <= 0:
        return []
    end_addr = addr + length_bytes
    cur = addr
    bursts: list[dict] = []
    full_mask = (1 << bus_width_bytes) - 1

    while cur < end_addr:
        aligned_first = (cur // bus_width_bytes) * bus_width_bytes
        page_end = ((aligned_first // 4096) + 1) * 4096
        # Last byte covered if we take K beats starting at aligned_first is aligned_first + K * bus_width_bytes
        max_beats_4k = (page_end - aligned_first) // bus_width_bytes
        rem_beats_total = (end_addr - aligned_first + bus_width_bytes - 1) // bus_width_bytes
        n_beats = min(256, max_beats_4k, rem_beats_total)

        wstrb: list[int] = []
        for k in range(n_beats):
            b_start = aligned_first + k * bus_width_bytes
            b_end = b_start + bus_width_bytes
            lo = max(cur, b_start) - b_start
            hi = min(end_addr, b_end) - b_start
            if lo == 0 and hi == bus_width_bytes:
                mask = full_mask
            else:
                mask = ((1 << hi) - 1) ^ ((1 << lo) - 1)
            wstrb.append(mask)

        bursts.append({
            "awaddr": cur,
            "awlen": n_beats - 1,
            "wstrb": wstrb,
        })
        cur = min(end_addr, aligned_first + n_beats * bus_width_bytes)
    return bursts
""",
        "test": r"""
# 1. Unaligned crossing 4KB boundary AND exceeding 256 beats!
res = split_axi4_write(0x0FF3, 4096 + 37, 8)
# Beat 0 starts at 0x0FF3 (aligned 0x0FF0): only 2 beats fit before 0x1000 (0x0FF0..0x0FF7, 0x0FF8..0x0FFF)!
assert res[0]["awaddr"] == 0x0FF3
assert res[0]["awlen"] == 1
assert res[0]["wstrb"] == [0b11111000, 0b11111111]
# Next 4096 bytes at 0x1000 with 8-byte bus = 512 beats -> split into TWO 256-beat bursts (awlen=255 each)!
assert res[1]["awaddr"] == 0x1000 and res[1]["awlen"] == 255 and all(m == 0xFF for m in res[1]["wstrb"])
assert res[2]["awaddr"] == 0x1800 and res[2]["awlen"] == 255 and all(m == 0xFF for m in res[2]["wstrb"])
# Remaining bytes: total end = 0x0FF3 + 4133 = 0x2018 -> 0x2000..0x2018 = 24 bytes = 3 beats
assert res[3]["awaddr"] == 0x2000 and res[3]["awlen"] == 2 and res[3]["wstrb"] == [0xFF, 0xFF, 0xFF]
assert len(res) == 4

# 2. Sub-word single-beat write in middle of lanes
r2 = split_axi4_write(0x2002, 3, 8)
assert r2 == [{"awaddr": 0x2002, "awlen": 0, "wstrb": [0b00011100]}]
""",
    },
    {
        "id": "C2_hw_mesi_snooping_coherence",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["simulate_mesi"],
        "prompt": (
            "Write a Python function `simulate_mesi(n_cores: int, ops: list[tuple[int, str, int]]) -> dict` simulating an `n_cores` "
            "(`1 <= n_cores <= 8`) private-cache snooping **MESI** coherence protocol (infinite-capacity caches, cache-line address `line_addr: int`).\n"
            "Initial state of all lines in all cores is `'I'` (Invalid).\n"
            "Each op is `(core_id, kind, line_addr)` where `kind` is `'R'` (Read) or `'W'` (Write). Rules:\n"
            "- **Read `'R'` by `c`**:\n"
            "  - Hit in `'M'`, `'E'`, or `'S'`: state unchanged, no bus transaction.\n"
            "  - Miss in `'I'`: issues `BusRd` (`bus_rd += 1`).\n"
            "    - If NO other core holds the line (`all others == 'I'`), `c` enters `'E'`.\n"
            "    - Otherwise, if another core holds `'M'`, that owner flushes dirty data to memory/requester (`writebacks += 1`) and downgrades `'M' -> 'S'`; any core holding `'E'` downgrades `'E' -> 'S'`; and `c` enters `'S'`.\n"
            "- **Write `'W'` by `c`**:\n"
            "  - Hit in `'M'`: stays `'M'`, no bus transaction.\n"
            "  - Hit in `'E'`: silent upgrade `'E' -> 'M'`, NO bus transaction!\n"
            "  - Hit in `'S'`: issues `BusUpgr` (`bus_upgr += 1`), invalidating all other cores holding `'S'` (`'S' -> 'I'`), and `c` enters `'M'` (no writeback).\n"
            "  - Miss in `'I'`: issues `BusRdX` (`bus_rdx += 1`). If another core holds `'M'`, it flushes dirty data (`writebacks += 1`) and transitions `'M' -> 'I'`; any cores holding `'E'` or `'S'` transition to `'I'`; and `c` enters `'M'`.\n"
            "Return `{'bus_rd': int, 'bus_rdx': int, 'bus_upgr': int, 'writebacks': int, 'states': dict[int, list[str]]}` where `states[line_addr]` is the list of `n_cores` final states (`'M'|'E'|'S'|'I'`) for every accessed `line_addr`.\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
def simulate_mesi(n_cores: int, ops: list[tuple[int, str, int]]) -> dict:
    states: dict[int, list[str]] = {}
    bus_rd = bus_rdx = bus_upgr = writebacks = 0

    for cid, kind, addr in ops:
        st = states.setdefault(addr, ["I"] * n_cores)
        cur = st[cid]
        if kind == "R":
            if cur in ("M", "E", "S"):
                continue
            bus_rd += 1
            others = [i for i in range(n_cores) if i != cid and st[i] != "I"]
            if not others:
                st[cid] = "E"
            else:
                for i in others:
                    if st[i] == "M":
                        writebacks += 1
                    st[i] = "S"
                st[cid] = "S"
        elif kind == "W":
            if cur == "M":
                continue
            elif cur == "E":
                st[cid] = "M"
            elif cur == "S":
                bus_upgr += 1
                for i in range(n_cores):
                    if i != cid and st[i] != "I":
                        st[i] = "I"
                st[cid] = "M"
            else:
                bus_rdx += 1
                for i in range(n_cores):
                    if i != cid and st[i] != "I":
                        if st[i] == "M":
                            writebacks += 1
                        st[i] = "I"
                st[cid] = "M"

    return {
        "bus_rd": bus_rd,
        "bus_rdx": bus_rdx,
        "bus_upgr": bus_upgr,
        "writebacks": writebacks,
        "states": states,
    }
""",
        "test": r"""
trace = [
    (0, "R", 0x100),  # BusRd -> C0=E
    (0, "W", 0x100),  # silent E->M! (0 bus ops)
    (1, "R", 0x100),  # BusRd -> C0 flushes M->S (wb=1), C1=S
    (2, "R", 0x100),  # BusRd -> C2=S (no wb)
    (1, "W", 0x100),  # BusUpgr -> C0=I, C2=I, C1=M
    (3, "W", 0x100),  # BusRdX -> C1 flushes M->I (wb=2), C3=M
    (2, "W", 0x200),  # BusRdX -> C2=M on line 0x200
    (2, "R", 0x200),  # Hit in M
]
res = simulate_mesi(4, trace)
assert res == {
    "bus_rd": 3,
    "bus_rdx": 2,
    "bus_upgr": 1,
    "writebacks": 2,
    "states": {
        0x100: ["I", "I", "I", "M"],
        0x200: ["I", "I", "M", "I"],
    },
}
""",
    },
    {
        "id": "C3_hw_rv32_5stage_hazard_sim",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["simulate_rv32_pipeline"],
        "prompt": (
            "Write a Python function `simulate_rv32_pipeline(prog: list[tuple], init_mem: dict[int, int] | None = None) -> tuple[int, list[int], dict[int, int]]` "
            "executing a 5-stage in-order pipelined 32-bit processor (`IF, ID, EX, MEM, WB`, registers `x0..x31` initialized to `0`, `x0` hardwired to `0`, "
            "32-bit unsigned two's-complement wrap `0..0xFFFFFFFF`, word-addressed byte-offset memory `mem[addr]`).\n"
            "Instruction tuples (PC = index `0..len(prog)-1`, halts cleanly when no more instructions are in the pipeline and `PC >= len(prog)`):\n"
            "- `('ADD', rd, rs1, rs2)`, `('SUB', rd, rs1, rs2)`, `('ADDI', rd, rs1, imm)` (1-cycle `EX`)\n"
            "- `('MUL', rd, rs1, rs2)` (**unpipelined 3-cycle `EX`**: occupies `EX` for 3 cycles, stalling `ID` and `IF` behind it for 2 extra cycles)\n"
            "- `('LW', rd, rs1, offset)`: `rd = mem.get((reg[rs1] + offset) & 0xFFFFFFFF, 0)` (available at end of `MEM`)\n"
            "- `('SW', rs2, rs1, offset)`: `mem[(reg[rs1] + offset) & 0xFFFFFFFF] = reg[rs2]` (committed in `MEM`)\n"
            "- `('BEQ', rs1, rs2, target_pc)` / `('BNE', rs1, rs2, target_pc)`: **resolved in `EX`** (predict-not-taken: `IF` always fetches `pc + 1` each non-stalled cycle; when a branch in `EX` is **TAKEN**, the two wrong-path instructions currently in `ID` and `IF` are flushed to bubbles and next cycle `IF` fetches `target_pc`!).\n"
            "Forwarding & Hazard rules:\n"
            "- Full `EX/MEM -> EX` and `MEM/WB -> EX` forwarding into `EX` (for ALU, MUL, LW/SW address, SW store data in `EX`, and BEQ/BNE comparison in `EX`).\n"
            "- **Load-Use Hazard**: If an instruction in `ID` reads a non-zero register `r != 0` that is the destination `rd` of an `'LW'` currently in `EX`, `ID` and `IF` stall for **1 cycle** (inserting a bubble into `EX`).\n"
            "Return `(total_cycles, regs_32, final_mem)` where `total_cycles` is the cycle number (`1`-indexed) on which the LAST committed instruction completes `WB` (`0` if `prog` is empty).\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
MASK32 = 0xFFFFFFFF

def s32(v: int) -> int:
    v &= MASK32
    return v - 0x100000000 if (v & 0x80000000) else v

def simulate_rv32_pipeline(prog: list[tuple], init_mem: dict[int, int] | None = None) -> tuple[int, list[int], dict[int, int]]:
    regs = [0] * 32
    mem = { (k & MASK32): (v & MASK32) for k, v in (init_mem or {}).items() }
    if not prog:
        return 0, regs, mem

    def src_regs(ins: tuple) -> list[int]:
        op = ins[0]
        if op in ("ADD", "SUB", "MUL"):
            return [ins[2], ins[3]]
        elif op in ("ADDI", "LW"):
            return [ins[2]]
        elif op == "SW":
            return [ins[1], ins[2]]
        elif op in ("BEQ", "BNE"):
            return [ins[1], ins[2]]
        return []

    pc = 0
    # Pipeline latches before current cycle edge:
    if_id = None   # {"ins": tuple, "pc": int}
    id_ex = None   # {"ins": tuple, "pc": int, "rem": int}
    ex_mem = None  # {"ins": tuple, "alu": int, "rs2_val": int, "rd": int}
    mem_wb = None  # {"rd": int, "val": int, "valid": bool}

    cycle = 0
    last_wb_cycle = 0

    while pc < len(prog) or if_id is not None or id_ex is not None or ex_mem is not None or mem_wb is not None:
        cycle += 1
        if cycle > 200000:
            raise RuntimeError("Pipeline infinite loop")

        # Snapshot forwarded values available DURING this cycle (before clock edge):
        # Priority: ex_mem (non-LW) > mem_wb > regs
        fwd_ex_mem_rd = ex_mem["rd"] if (ex_mem is not None and ex_mem["ins"][0] != "LW") else 0
        fwd_ex_mem_val = ex_mem["alu"] if ex_mem is not None else 0
        fwd_mem_wb_rd = mem_wb["rd"] if mem_wb is not None else 0
        fwd_mem_wb_val = mem_wb["val"] if mem_wb is not None else 0

        # 1. WB stage writes architectural regfile (also readable in ID/EX via forwarding)
        if mem_wb is not None:
            last_wb_cycle = cycle
            if mem_wb["rd"] != 0:
                regs[mem_wb["rd"]] = mem_wb["val"] & MASK32

        def read_reg_ex(r: int) -> int:
            if r == 0:
                return 0
            if r == fwd_ex_mem_rd:
                return fwd_ex_mem_val & MASK32
            if r == fwd_mem_wb_rd:
                return fwd_mem_wb_val & MASK32
            return regs[r] & MASK32

        # 2. MEM stage -> produces next_mem_wb
        next_mem_wb = None
        if ex_mem is not None:
            ins = ex_mem["ins"]
            op = ins[0]
            if op == "LW":
                val = mem.get(ex_mem["alu"] & MASK32, 0) & MASK32
                next_mem_wb = {"rd": ex_mem["rd"], "val": val}
            elif op == "SW":
                mem[ex_mem["alu"] & MASK32] = ex_mem["rs2_val"] & MASK32
                next_mem_wb = {"rd": 0, "val": 0}
            else:
                next_mem_wb = {"rd": ex_mem["rd"], "val": ex_mem["alu"] & MASK32}
            # Wait: for LW in MEM right now, its loaded value `val` is what MEM/WB will hold NEXT cycle!

        # 3. EX stage
        next_ex_mem = None
        ex_busy_stall = False
        branch_taken = False
        branch_target = 0

        if id_ex is not None:
            if "latched_v1" not in id_ex:
                # Sample forwarded operands on first cycle in EX
                ins = id_ex["ins"]
                op = ins[0]
                if op in ("ADD", "SUB", "MUL"):
                    id_ex["latched_v1"] = read_reg_ex(ins[2])
                    id_ex["latched_v2"] = read_reg_ex(ins[3])
                elif op in ("ADDI", "LW"):
                    id_ex["latched_v1"] = read_reg_ex(ins[2])
                    id_ex["latched_v2"] = ins[3] & MASK32
                elif op == "SW":
                    id_ex["latched_v1"] = read_reg_ex(ins[2])  # base
                    id_ex["latched_v2"] = read_reg_ex(ins[1])  # store data
                elif op in ("BEQ", "BNE"):
                    id_ex["latched_v1"] = read_reg_ex(ins[1])
                    id_ex["latched_v2"] = read_reg_ex(ins[2])

            if id_ex["rem"] > 1:
                id_ex["rem"] -= 1
                ex_busy_stall = True
            else:
                ins = id_ex["ins"]
                op = ins[0]
                v1, v2 = id_ex["latched_v1"], id_ex["latched_v2"]
                if op == "ADD":
                    next_ex_mem = {"ins": ins, "alu": (v1 + v2) & MASK32, "rs2_val": 0, "rd": ins[1]}
                elif op == "SUB":
                    next_ex_mem = {"ins": ins, "alu": (v1 - v2) & MASK32, "rs2_val": 0, "rd": ins[1]}
                elif op == "ADDI":
                    next_ex_mem = {"ins": ins, "alu": (v1 + v2) & MASK32, "rs2_val": 0, "rd": ins[1]}
                elif op == "MUL":
                    next_ex_mem = {"ins": ins, "alu": (s32(v1) * s32(v2)) & MASK32, "rs2_val": 0, "rd": ins[1]}
                elif op == "LW":
                    next_ex_mem = {"ins": ins, "alu": (v1 + (ins[3] & MASK32)) & MASK32, "rs2_val": 0, "rd": ins[1]}
                elif op == "SW":
                    next_ex_mem = {"ins": ins, "alu": (v1 + (ins[3] & MASK32)) & MASK32, "rs2_val": v2, "rd": 0}
                elif op in ("BEQ", "BNE"):
                    cond = (v1 == v2) if op == "BEQ" else (v1 != v2)
                    if cond:
                        branch_taken = True
                        branch_target = ins[3]
                    next_ex_mem = {"ins": ins, "alu": 0, "rs2_val": 0, "rd": 0}

        # 4. ID & IF stages
        if ex_busy_stall:
            next_id_ex = id_ex
            next_if_id = if_id
            next_pc = pc
        elif branch_taken:
            # Flush instructions currently in ID and IF!
            next_id_ex = None
            next_if_id = None
            next_pc = branch_target
        else:
            # Check load-use hazard between instruction currently leaving EX (which was LW in id_ex!) and if_id in ID
            load_use_stall = False
            if id_ex is not None and id_ex["ins"][0] == "LW" and id_ex["ins"][1] != 0 and if_id is not None:
                lw_rd = id_ex["ins"][1]
                if lw_rd in src_regs(if_id["ins"]):
                    load_use_stall = True

            if load_use_stall:
                next_id_ex = None
                next_if_id = if_id
                next_pc = pc
            else:
                if if_id is not None:
                    rem = 3 if if_id["ins"][0] == "MUL" else 1
                    next_id_ex = {"ins": if_id["ins"], "pc": if_id["pc"], "rem": rem}
                else:
                    next_id_ex = None

                if 0 <= pc < len(prog):
                    next_if_id = {"ins": prog[pc], "pc": pc}
                    next_pc = pc + 1
                else:
                    next_if_id = None
                    next_pc = pc

        mem_wb = next_mem_wb
        ex_mem = next_ex_mem
        id_ex = next_id_ex
        if_id = next_if_id
        pc = next_pc

    return last_wb_cycle, regs, mem
""",
        "test": r"""
# 1. Single instruction = 5 cycles
c1, r1, _ = simulate_rv32_pipeline([("ADDI", 1, 0, 42)])
assert c1 == 5 and r1[1] == 42

# 2. Load-use stall (+1 cycle) + 3-cycle MUL (+2 cycles) + EX forwarding + loop branch flush (+2 bubbles per taken branch)
prog = [
    ("LW",   1, 0, 100),   # pc=0: x1 = mem[100] = 7
    ("ADD",  2, 1, 1),     # pc=1: load-use stall (1 cyc), x2 = 14
    ("ADDI", 3, 0, 3),     # pc=2: x3 = 3 (loop counter)
    ("ADDI", 4, 0, 1),     # pc=3: x4 = 1
    ("MUL",  2, 2, 1),     # pc=4: 3-cyc MUL: x2 *= 7 (14 -> 98 -> 686 -> 4802)
    ("SUB",  3, 3, 4),     # pc=5: x3 -= 1
    ("BNE",  3, 0, 4),     # pc=6: taken twice (flushes IF+ID = 2 bubbles each time), not-taken 3rd time
    ("SW",   2, 0, 104),   # pc=7: mem[104] = 4802
]
cyc, regs, mem = simulate_rv32_pipeline(prog, {100: 7})
assert regs[2] == 4802 and regs[3] == 0 and mem[104] == 4802
# Verify exact cycle count:
# pc0 WB=5
# pc1 stalls 1 -> WB=7
# pc2 WB=8, pc3 WB=9
# iter1: pc4(MUL 3cyc) WB=12, pc5 WB=13, pc6(BNE taken in EX at cyc 11 -> next fetch pc4 at cyc 12!) WB=14
# iter2: pc4 IF=12,ID=13,EX=14..16,MEM=17,WB=18; pc5 WB=19; pc6(taken in EX at cyc 17) WB=20
# iter3: pc4 IF=18,ID=19,EX=20..22,MEM=23,WB=24; pc5 WB=25; pc6(not-taken) WB=26; pc7(SW) WB=27!
assert cyc == 29, f"expected 29 cycles, got {cyc}"
""",
    },
    {
        "id": "C4_hw_reed_solomon_rs15_11_gf256",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["rs15_11_encode", "rs15_11_decode"],
        "prompt": (
            "Write two Python functions `rs15_11_encode(msg: list[int]) -> list[int]` and `rs15_11_decode(cw: list[int]) -> list[int] | None` "
            "implementing systematic Reed-Solomon `RS(15, 11)` over `GF(2^8)` with primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11D`), "
            "primitive element `alpha = 2`, and `2t = 4` consecutive generator roots `alpha^0, alpha^1, alpha^2, alpha^3` "
            "(i.e. `g(x) = (x - 1)(x - 2)(x - 4)(x - 8)` over `GF(2^8)`).\n"
            "Conventions:\n"
            "- Polynomials are represented highest-degree-first: `cw[0]` is the `x^14` coefficient and `cw[14]` is the `x^0` coefficient.\n"
            "- `rs15_11_encode(msg)` takes `11` bytes (`0..255`) and appends `4` parity bytes so `cw = msg + parity` (`len == 15`) satisfies `cw(alpha^k) == 0` for `k = 0, 1, 2, 3`.\n"
            "- `rs15_11_decode(cw)` takes `15` bytes (`0..255`), corrects up to `t = 2` arbitrary byte errors anywhere in `cw[0..14]`, verifies all 4 syndromes of the corrected codeword are `0`, and returns the `11`-byte recovered message `corrected[:11]` — or returns `None` if more than `2` errors occurred / decoding fails!\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
EXP = [0] * 512
LOG = [0] * 256
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]

def gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]

def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError
    return 0 if a == 0 else EXP[(LOG[a] - LOG[b]) % 255]

def poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] ^= gf_mul(a, b)
    return out

def poly_eval_horner(cw: list[int], x: int) -> int:
    y = 0
    for c in cw:
        y = gf_mul(y, x) ^ c
    return y

GEN = [1]
for _k in range(4):
    GEN = poly_mul(GEN, [1, EXP[_k]])

def rs15_11_encode(msg: list[int]) -> list[int]:
    assert len(msg) == 11
    work = list(msg) + [0, 0, 0, 0]
    for i in range(11):
        coef = work[i]
        if coef:
            for j in range(1, 5):
                work[i + j] ^= gf_mul(GEN[j], coef)
    return list(msg) + work[11:]

def rs15_11_decode(cw: list[int]) -> list[int] | None:
    if len(cw) != 15:
        return None
    synd = [poly_eval_horner(cw, EXP[k]) for k in range(4)]
    if all(s == 0 for s in synd):
        return list(cw[:11])

    # Berlekamp-Massey (ascending degree: C[0] = 1)
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for n in range(4):
        d = synd[n]
        for i in range(1, L + 1):
            if i < len(C) and C[i] and synd[n - i]:
                d ^= gf_mul(C[i], synd[n - i])
        if d == 0:
            m += 1
        else:
            T = list(C)
            coef = gf_div(d, b)
            need = len(B) + m
            if len(C) < need:
                C.extend([0] * (need - len(C)))
            for i, bv in enumerate(B):
                if bv:
                    C[i + m] ^= gf_mul(coef, bv)
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1

    if L > 2 or L != len(C) - 1:
        # trim trailing zeros first
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        if L > 2 or L != len(C) - 1 or L == 0:
            return None

    # Chien search over positions j in 0..14 (degree power p = 14 - j, X_l = alpha^p, root at X_l^{-1} = alpha^{-p})
    err_pos_pow: list[tuple[int, int]] = []
    for idx in range(15):
        p = 14 - idx
        x_inv = EXP[(255 - p) % 255]
        # eval C(x_inv) where C is ascending degree
        val = 0
        xp = 1
        for c in C:
            val ^= gf_mul(c, xp)
            xp = gf_mul(xp, x_inv)
        if val == 0:
            err_pos_pow.append((idx, p))

    if len(err_pos_pow) != L:
        return None

    # Error evaluator Omega(z) = S(z) * C(z) mod z^4 (ascending degree)
    omega = [0] * 4
    for i in range(4):
        for j, cj in enumerate(C):
            if i + j < 4:
                omega[i + j] ^= gf_mul(synd[i], cj)

    # Formal derivative C'(z) in char 2: C'(z) = sum_{odd k} C[k] * z^{k-1}
    fixed = list(cw)
    for idx, p in err_pos_pow:
        x_l = EXP[p]
        x_inv = EXP[(255 - p) % 255]
        # Omega(x_inv)
        om_val = 0
        xp = 1
        for o in omega:
            om_val ^= gf_mul(o, xp)
            xp = gf_mul(xp, x_inv)
        # C'(x_inv)
        cp_val = 0
        xp = 1
        for k in range(1, len(C), 2):
            cp_val ^= gf_mul(C[k], xp)
            xp = gf_mul(xp, gf_mul(x_inv, x_inv))
        if cp_val == 0:
            return None
        # Since b0 = 0 (first root alpha^0 = 1): e_l = X_l^{1 - b0} * Omega(X_l^{-1}) / C'(X_l^{-1})?
        # Wait: let's check Forney's exact exponent for b0=0!
        # S_k = sum e_l * X_l^{k + b0}. With b0 = 0:
        # S(z) = sum_{k>=0} (sum_l e_l X_l^k) z^k = sum_l e_l / (1 - X_l z).
        # Omega(z) = S(z) C(z) => at z = X_l^{-1}, Omega(X_l^{-1}) = e_l * prod_{m != l} (1 - X_m X_l^{-1}),
        # and C(z) = prod_m (1 - X_m z) => C'(z) = sum_r (-X_r) prod_{m != r} (1 - X_m z)
        # => C'(X_l^{-1}) = X_l * prod_{m != l} (1 - X_m X_l^{-1}) in char 2!
        # Therefore e_l = X_l * Omega(X_l^{-1}) / C'(X_l^{-1})!
        mag = gf_mul(x_l, gf_div(om_val, cp_val))
        fixed[idx] ^= mag

    if any(poly_eval_horner(fixed, EXP[k]) != 0 for k in range(4)):
        return None
    return fixed[:11]
""",
        "test": r"""
import random
rng = random.Random(2026)
msg = [17, 0, 255, 42, 99, 128, 1, 2, 3, 200, 77]
cw = rs15_11_encode(msg)
assert len(cw) == 15 and cw[:11] == msg
assert rs15_11_decode(cw) == msg

# Exhaustively verify ALL 15 single-byte errors and ALL 105 double-byte error positions!
for i in range(15):
    corrupted = list(cw)
    corrupted[i] ^= rng.randint(1, 255)
    assert rs15_11_decode(corrupted) == msg
for i in range(15):
    for j in range(i + 1, 15):
        corrupted = list(cw)
        corrupted[i] ^= rng.randint(1, 255)
        corrupted[j] ^= rng.randint(1, 255)
        assert rs15_11_decode(corrupted) == msg

# 3-byte uncorrectable errors must NOT return a wrong codeword with non-zero syndromes (and for typical 3-error bursts return None)
n_none = 0
for _ in range(40):
    idxs = rng.sample(range(15), 3)
    corrupted = list(cw)
    for k in idxs:
        corrupted[k] ^= rng.randint(1, 255)
    out = rs15_11_decode(corrupted)
    if out is None:
        n_none += 1
assert n_none >= 30
""",
    },
    {
        "id": "C5_hw_kalman_joseph_nis_gate",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["run_gated_kalman_1d"],
        "prompt": (
            "Write a Python function `run_gated_kalman_1d(x0: tuple[float, float], P0: tuple[tuple[float, float], tuple[float, float]], "
            "q_accel_var: float, r_pos_var: float, nis_threshold: float, steps: list[tuple[float, float | None]]) -> dict` "
            "implementing a 2-state 1D kinematic (`state = [pos, vel]^T`) discrete Kalman Filter with variable time step `dt > 0`, "
            "piecewise-white-acceleration process noise, Mahalanobis **NIS (`Normalized Innovation Squared`) outlier gating**, and "
            "**Joseph-form covariance update**.\n"
            "Exact equations for each `(dt, z_pos)` in `steps`:\n"
            "1. **Predict**: `F = [[1, dt], [0, 1]]`, `G = [0.5 * dt^2, dt]^T`, `Q = q_accel_var * (G @ G^T)` "
            "(i.e. `[[0.25*dt^4, 0.5*dt^3], [0.5*dt^3, dt^2]] * q_accel_var`), `x_pred = F @ x`, `P_pred = F @ P @ F^T + Q`.\n"
            "2. **Measurement (`H = [1, 0]`)**:\n"
            "   - If `z_pos is None`: skip update (`x = x_pred`, `P = P_pred`).\n"
            "   - Otherwise compute innovation `y = z_pos - x_pred[0]`, innovation variance `S = P_pred[0][0] + r_pos_var`, and `nis = (y * y) / S`.\n"
            "   - If `nis > nis_threshold`: **reject outlier** (`rejected += 1`, `x = x_pred`, `P = P_pred`).\n"
            "   - Else (`accepted += 1`): `K = [P_pred[0][0] / S, P_pred[1][0] / S]^T`, `x = x_pred + K * y`, and **Joseph-form update** "
            "`P = (I - K H) P_pred (I - K H)^T + K r_pos_var K^T`.\n"
            "Return `{'pos': float, 'vel': float, 'P': [[float, float], [float, float]], 'accepted': int, 'rejected': int}`.\n"
            "Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
def run_gated_kalman_1d(
    x0: tuple[float, float],
    P0: tuple[tuple[float, float], tuple[float, float]],
    q_accel_var: float,
    r_pos_var: float,
    nis_threshold: float,
    steps: list[tuple[float, float | None]],
) -> dict:
    p, v = float(x0[0]), float(x0[1])
    p00, p01 = float(P0[0][0]), float(P0[0][1])
    p10, p11 = float(P0[1][0]), float(P0[1][1])
    accepted = rejected = 0

    for dt, z in steps:
        dt = float(dt)
        # Predict x
        pn = p + dt * v
        vn = v
        # F P F^T + Q
        q00 = 0.25 * (dt ** 4) * q_accel_var
        q01 = 0.5 * (dt ** 3) * q_accel_var
        q11 = (dt ** 2) * q_accel_var

        fp00 = p00 + dt * p10
        fp01 = p01 + dt * p11
        fp10 = p10
        fp11 = p11

        pp00 = fp00 + dt * fp01 + q00
        pp01 = fp01 + q01
        pp10 = fp10 + dt * fp11 + q01
        pp11 = fp11 + q11

        if z is None:
            p, v = pn, vn
            p00, p01, p10, p11 = pp00, pp01, pp10, pp11
            continue

        y = float(z) - pn
        S = pp00 + r_pos_var
        nis = (y * y) / S
        if nis > nis_threshold:
            rejected += 1
            p, v = pn, vn
            p00, p01, p10, p11 = pp00, pp01, pp10, pp11
            continue

        accepted += 1
        k0 = pp00 / S
        k1 = pp10 / S
        p = pn + k0 * y
        v = vn + k1 * y

        # I - K H = [[1 - k0, 0], [-k1, 1]]
        a00 = 1.0 - k0
        a10 = -k1
        # A @ P_pred
        ap00 = a00 * pp00
        ap01 = a00 * pp01
        ap10 = a10 * pp00 + pp10
        ap11 = a10 * pp01 + pp11
        # (A @ P_pred) @ A^T + K * r * K^T where A^T = [[a00, a10], [0, 1]]
        p00 = ap00 * a00 + k0 * k0 * r_pos_var
        p01 = ap00 * a10 + ap01 + k0 * k1 * r_pos_var
        p10 = ap10 * a00 + k1 * k0 * r_pos_var
        p11 = ap10 * a10 + ap11 + k1 * k1 * r_pos_var

    return {
        "pos": p,
        "vel": v,
        "P": [[p00, p01], [p10, p11]],
        "accepted": accepted,
        "rejected": rejected,
    }
""",
        "test": r"""
# Constant velocity v=2.0 m/s from pos=0.0, with one missing dropout (None) and two huge GPS spoofing spikes (+500m, -300m)!
steps = [
    (0.5, 1.02),
    (0.5, 1.98),
    (0.5, 500.0),   # outlier -> reject
    (0.5, None),    # dropout
    (1.0, 6.01),    # t=3.0 -> pos ~ 6.0
    (0.5, -300.0),  # outlier -> reject
    (0.5, 8.00),    # t=4.0 -> pos ~ 8.0
]
out = run_gated_kalman_1d((0.0, 0.0), ((10.0, 0.0), (0.0, 10.0)), 0.1, 0.04, 9.21, steps)
assert out["accepted"] == 4 and out["rejected"] == 2
assert abs(out["pos"] - 8.0) < 0.15
assert abs(out["vel"] - 2.0) < 0.15
# Symmetry & positive-definiteness check
P = out["P"]
assert abs(P[0][1] - P[1][0]) < 1e-12
assert P[0][0] > 0 and (P[0][0] * P[1][1] - P[0][1] * P[1][0]) > 0
""",
    },
    {
        "id": "C6_hw_tomasulo_rob_ooo_sim",
        "track": "silicon_hardware_sim",
        "lang": "python",
        "keywords": ["simulate_tomasulo_rob"],
        "prompt": (
            "Write a Python function `simulate_tomasulo_rob(prog: list[tuple]) -> tuple[int, list[int]]` simulating a cycle-exact "
            "single-issue Out-of-Order **Tomasulo + 4-entry Reorder Buffer (`ROB`)** core on architectural integer registers `r0..r7` (initialized to `0`).\n"
            "Instructions: `('ADD', rd, rs1, rs2)` (`1` exec cycle), `('SUB', rd, rs1, rs2)` (`1` exec cycle), `('MUL', rd, rs1, rs2)` (`4` exec cycles), `('ADDI', rd, rs1, imm)` (`1` exec cycle).\n"
            "Microarchitecture rules (evaluated on each cycle `1, 2, ...` until all instructions commit):\n"
            "1. **Resources**: `4`-entry FIFO `ROB`, `2` ALU Reservation Stations (`ADD/SUB/ADDI`), and `2` MUL Reservation Stations (`MUL`).\n"
            "2. **Stage order within a single cycle** (so newly freed slots/broadcasts take effect cleanly on the NEXT cycle, except as noted):\n"
            "   - **Commit**: If the oldest `ROB` head entry finished `WriteResult` in a **strictly earlier** cycle (`write_cycle < cycle`), it commits (`1` commit/cycle max), updating architectural `regs[rd]` (if it is still the latest rename? Only update architectural `regs[rd]`, and clear `rat[rd]` ONLY if `rat[rd]` still points to this `ROB` entry) and freeing its `ROB` slot **at end of cycle** (available for Issue on `cycle + 1`).\n"
            "   - **WriteResult (`CDB`, 1 broadcast/cycle)**: Among all Reservation Stations whose execution finished in a **strictly earlier** cycle (`exec_end_cycle < cycle`), pick the single one with the **oldest instruction (`smallest issue_seq`)** to broadcast on the `CDB`: marks its `ROB` entry ready (`write_cycle = cycle`), wakes any waiting RS operands matching that `ROB` tag (so they can start Execute on `cycle + 1`), and frees that RS **at end of cycle** (available for Issue on `cycle + 1`).\n"
            "   - **Execute**: Any RS currently in `Execute` advances; any waiting RS whose operands were ALREADY ready before this cycle's `CDB` broadcast begins executing on `cycle` (so a `1`-cycle ALU op starting Execute on `cycle` has `exec_end_cycle = cycle` and becomes eligible for `CDB` on `cycle + 1`; a `4`-cycle MUL starting on `cycle` has `exec_end_cycle = cycle + 3` and becomes eligible for `CDB` on `cycle + 4`).\n"
            "   - **Issue (in-order, 1 instr/cycle)**: If `pc < len(prog)` and there is a free `ROB` slot (at start of cycle) AND a free RS of the required type (`ALU` or `MUL`, at start of cycle), allocate `ROB` + `RS`, read operands (from `ROB` value if `rat[rs]` points to an already-written `ROB` entry — INCLUDING one written on THIS cycle's `CDB`! — else wait on `rat[rs]`, else read architectural `regs[rs]`), set `rat[rd] = rob_tag`, and advance `pc += 1` (the newly issued RS starts `Execute` on `cycle + 1` at earliest).\n"
            "Return `(last_commit_cycle, regs_8)` (`0, [0]*8` if `prog` is empty). Return ONLY a single ```python``` block."
        ),
        "oracle": r"""
def simulate_tomasulo_rob(prog: list[tuple]) -> tuple[int, list[int]]:
    regs = [0] * 8
    if not prog:
        return 0, regs

    rat: list[int | None] = [None] * 8
    rob: list[dict] = []  # max 4 active entries
    rs_alu: list[dict] = []  # max 2
    rs_mul: list[dict] = []  # max 2

    pc = 0
    seq_counter = 0
    cycle = 0
    last_commit_cycle = 0

    while pc < len(prog) or rob:
        cycle += 1
        if cycle > 100000:
            raise RuntimeError("OoO deadlock")

        rob_full_at_start = len(rob) >= 4
        alu_full_at_start = len(rs_alu) >= 2
        mul_full_at_start = len(rs_mul) >= 2

        # Snapshot operand readiness at start of cycle (before this cycle's CDB broadcast)
        ready_at_start_ids = {
            id(rs)
            for pool in (rs_alu, rs_mul)
            for rs in pool
            if not rs["started"] and rs["q1"] is None and rs["q2"] is None
        }

        # 1. Commit (max 1 oldest ROB entry if write_cycle < cycle)
        committed_rob_tag = None
        if rob and rob[0]["ready"] and rob[0]["write_cycle"] < cycle:
            head = rob[0]
            regs[head["rd"]] = head["val"]
            if rat[head["rd"]] == head["tag"]:
                rat[head["rd"]] = None
            committed_rob_tag = head["tag"]
            last_commit_cycle = cycle

        # 2. WriteResult (CDB: max 1 oldest finished RS with exec_end_cycle < cycle)
        cdb_cands = [
            rs for pool in (rs_alu, rs_mul) for rs in pool
            if rs["started"] and rs["exec_end_cycle"] < cycle
        ]
        freed_rs = None
        if cdb_cands:
            winner = min(cdb_cands, key=lambda r: r["seq"])
            freed_rs = winner
            tag = winner["rob_tag"]
            val = winner["result"]
            for entry in rob:
                if entry["tag"] == tag:
                    entry["ready"] = True
                    entry["val"] = val
                    entry["write_cycle"] = cycle
                    break
            for pool in (rs_alu, rs_mul):
                for rs in pool:
                    if rs["q1"] == tag:
                        rs["q1"] = None
                        rs["v1"] = val
                    if rs["q2"] == tag:
                        rs["q2"] = None
                        rs["v2"] = val

        # 3. Execute: start any RS whose operands were ALREADY ready at start of cycle
        for pool in (rs_alu, rs_mul):
            for rs in pool:
                if id(rs) in ready_at_start_ids:
                    rs["started"] = True
                    lat = 4 if rs["op"] == "MUL" else 1
                    rs["exec_end_cycle"] = cycle + lat - 1
                    if rs["op"] == "ADD":
                        rs["result"] = rs["v1"] + rs["v2"]
                    elif rs["op"] == "SUB":
                        rs["result"] = rs["v1"] - rs["v2"]
                    elif rs["op"] == "ADDI":
                        rs["result"] = rs["v1"] + rs["v2"]
                    elif rs["op"] == "MUL":
                        rs["result"] = rs["v1"] * rs["v2"]

        # 4. Issue (1 instr/cycle if resources were free at start of cycle)
        if pc < len(prog) and not rob_full_at_start:
            ins = prog[pc]
            op = ins[0]
            need_mul = (op == "MUL")
            can_issue = (not mul_full_at_start) if need_mul else (not alu_full_at_start)
            if can_issue:
                seq_counter += 1
                tag = seq_counter

                def resolve_src(reg_idx: int) -> tuple[int | None, int]:
                    t = rat[reg_idx]
                    if t is None:
                        return None, regs[reg_idx]
                    for entry in rob:
                        if entry["tag"] == t:
                            if entry["ready"]:
                                return None, entry["val"]
                            return t, 0
                    return None, regs[reg_idx]

                rd = ins[1]
                q1, v1 = resolve_src(ins[2])
                if op == "ADDI":
                    q2, v2 = None, ins[3]
                else:
                    q2, v2 = resolve_src(ins[3])

                rob.append({
                    "tag": tag,
                    "rd": rd,
                    "ready": False,
                    "val": 0,
                    "write_cycle": 10**18,
                })
                rat[rd] = tag
                new_rs = {
                    "seq": seq_counter,
                    "op": op,
                    "rob_tag": tag,
                    "q1": q1,
                    "v1": v1,
                    "q2": q2,
                    "v2": v2,
                    "started": False,
                    "exec_end_cycle": 10**18,
                    "result": 0,
                }
                if need_mul:
                    rs_mul.append(new_rs)
                else:
                    rs_alu.append(new_rs)
                pc += 1

        # End-of-cycle resource reclamation
        if committed_rob_tag is not None:
            rob.pop(0)
        if freed_rs is not None:
            if freed_rs in rs_alu:
                rs_alu.remove(freed_rs)
            elif freed_rs in rs_mul:
                rs_mul.remove(freed_rs)

    return last_commit_cycle, regs
""",
        "test": r"""
# 1. Single ADDI: Issue=1, Exec=2, CDB=3, Commit=4
c1, r1 = simulate_tomasulo_rob([("ADDI", 1, 0, 10)])
assert c1 == 4 and r1[1] == 10

# 2. OoO execution + WAW register renaming + CDB tie-break + ROB structural hazard:
# r1 = 5; r2 = r1 * 6 (slow MUL, 4 cyc); r3 = 7 (executes OoO while MUL runs!); r1 = r3 + 2 (WAW on r1! Must NOT clobber MUL's r1 input AND architectural r1 must end at 9!)
prog = [
    ("ADDI", 1, 0, 5),   # seq1: Issue=1, Exec=2, CDB=3, Commit=4
    ("MUL",  2, 1, 1),   # seq2: Issue=2 (waits tag1), woken at CDB=3, Exec=4..7, CDB=8, Commit=9 -> r2=25
    ("ADDI", 3, 0, 7),   # seq3: Issue=3, Exec=4, CDB=5, Commit=10 (waits behind seq2 in ROB!)
    ("ADDI", 1, 3, 2),   # seq4: Issue=4 (waits tag3), woken at CDB=5, Exec=6, CDB=7, Commit=11 -> r1=9
    ("ADD",  4, 2, 1),   # seq5: ROB full on cyc 4! Freed at end of cyc 4 -> Issue=5 (waits tag2=r2, reads tag4 woken at CDB=7 & tag2 woken at CDB=8), Exec=9, CDB=10, Commit=12 -> r4=34
]
cyc, regs = simulate_tomasulo_rob(prog)
assert regs[1] == 9 and regs[2] == 25 and regs[3] == 7 and regs[4] == 34
assert cyc == 12, f"expected 12, got {cyc}"
""",
    },
]


def evaluate_response(task: dict[str, Any], resp_text: str) -> tuple[bool, str]:
    code = extract_code_block(resp_text, "c|cpp" if task["lang"] == "c" else "python")
    if task["lang"] == "c":
        return run_c99_harness(code, task["test"])
    return run_py_harness(code, task["test"])


def run_oracle_self_test() -> None:
    print(f"=== Running 18-Task Reference Oracle Self-Test ({len(TASKS)} tasks) ===", flush=True)
    assert len(TASKS) == 18, f"Expected 18 tasks, found {len(TASKS)}"
    passed = 0
    for t in TASKS:
        wrapped = f"```{t['lang']}\n{t['oracle']}\n```"
        ok, detail = evaluate_response(t, wrapped)
        print(f"  [{t['id']:42s}] oracle_pass={ok} | {detail.splitlines()[-1] if detail else ''}", flush=True)
        if not ok:
            raise AssertionError(f"Oracle failed for {t['id']}:\n{detail}")
        passed += 1
    print(f"=== ALL {passed}/{len(TASKS)} REFERENCE ORACLES PASSED 100%! ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dump-json", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_oracle_self_test()
    if args.dump_json:
        export = [{k: v for k, v in t.items() if k != "oracle"} for t in TASKS]
        args.dump_json.write_text(json.dumps(export, indent=2), encoding="utf-8")
        print(f"Exported {len(export)} shootout tasks to {args.dump_json}", flush=True)
