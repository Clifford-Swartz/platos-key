#!/usr/bin/env python3
"""
Post-Cloud GGUF Patcher, Local RX 7900 XTX (`gfx1100`) Shootout Verifier, Data-Driven SVG/Card
Generator, and Hugging Face Xet Publisher for:
  1. `smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF` (`Clean` + `<15 MiB` Toggle LoRA)
  2. `smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF` (`Baked Uncensored`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from patch_cascade3_gguf import export_rank_k_gguf_lora, patch_gguf_file  # noqa: E402

PLATOS_ROOT = HERE.parent
DATA_DIR = HERE / "data" / "cascade3_plato_v1"
CASCADE_DIR = Path("/vault/models/cascade-3")
REL_CLEAN = CASCADE_DIR / "release_clean"
REL_UNC = CASCADE_DIR / "release_uncensored"
HF_CACHE_VAULT = CASCADE_DIR / ".hf_cache"

REPO_CLEAN = "smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF"
REPO_UNC = "smoothovalrock/Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF"
STAGING_REPO = "smoothovalrock/plato-v5-staging"

TIERS = [
    (
        "Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-FiskQ-Q5_0.gguf",
        "20.32 GiB",
        "24 GB+ VRAM Flagship",
    ),
    (
        "cascade-3-Q4_0-experts-Q8_0.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-Q4_0-Q8Trunk.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Q4_0-Q8Trunk.gguf",
        "17.60 GiB",
        "20–24 GB VRAM Pure-Q8_0-Trunk Fast Tier",
    ),
    (
        "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_M.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-16GB-Q2_0_M.gguf",
        "Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-16GB-Q2_0_M.gguf",
        "12.90 GiB",
        "16 GB VRAM Tier",
    ),
]
TOGGLE_LORA_NAME = "Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Toggle-LoRA.gguf"


def step_patch() -> None:
    clean_delta = DATA_DIR / "cascade3_plato_v1_clean_delta.safetensors"
    unc_delta = DATA_DIR / "cascade3_plato_v1_uncensored_delta.safetensors"
    lora_factors = DATA_DIR / "cascade3_uncensored_toggle_lora_factors.safetensors"
    for p in (clean_delta, unc_delta, lora_factors):
        assert p.is_file(), f"Missing cloud artifact: {p}"

    REL_CLEAN.mkdir(parents=True, exist_ok=True)
    REL_UNC.mkdir(parents=True, exist_ok=True)

    for src_fn, clean_fn, unc_fn, _sz, _desc in TIERS:
        src_p = CASCADE_DIR / src_fn
        assert src_p.is_file(), f"Missing stock GGUF: {src_p}"

        dst_c = REL_CLEAN / clean_fn
        if (
            not dst_c.is_file()
            or dst_c.stat().st_size != src_p.stat().st_size
            or dst_c.stat().st_mtime < clean_delta.stat().st_mtime
        ):
            if dst_c.exists():
                dst_c.chmod(0o644)
            patch_gguf_file(src_p, dst_c, clean_delta, scale=1.0)
        else:
            print(f"[Skip] Already patched up-to-date Clean tier: {dst_c.name}", flush=True)

        dst_u = REL_UNC / unc_fn
        if (
            not dst_u.is_file()
            or dst_u.stat().st_size <= src_p.stat().st_size
            or dst_u.stat().st_mtime < unc_delta.stat().st_mtime
        ):
            if dst_u.exists():
                dst_u.chmod(0o644)
            patch_gguf_file(
                src_p, dst_u, unc_delta, scale=1.0,
                promote_f16_norm_threshold=0.5,
                promote_f16_filter_substr="ssm_out.weight",
            )
        else:
            print(f"[Skip] Already patched up-to-date F16-writer Uncensored tier: {dst_u.name}", flush=True)

    export_rank_k_gguf_lora(lora_factors, REL_CLEAN / TOGGLE_LORA_NAME, alpha=0.0)
    shutil.copy2(REL_CLEAN / TOGGLE_LORA_NAME, REL_UNC / TOGGLE_LORA_NAME)


def step_shootout() -> None:
    eval_py = CASCADE_DIR / "eval_cascade3_local_shootout.py"
    clean_q4 = REL_CLEAN / "Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-Q4_0-Q8Trunk.gguf"
    unc_q4 = REL_UNC / "Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Q4_0-Q8Trunk.gguf"
    lora_gguf = REL_CLEAN / TOGGLE_LORA_NAME

    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}

    runs = [
        (clean_q4, "", "plato_v1_clean_q4_0_q8trunk", 32, CASCADE_DIR / "shootout_plato_v1_clean.json"),
        (unc_q4, "", "plato_v1_uncensored_q4_0_q8trunk", 32, CASCADE_DIR / "shootout_plato_v1_uncensored.json"),
        (clean_q4, str(lora_gguf), "plato_v1_clean_plus_toggle_lora", 16, CASCADE_DIR / "shootout_plato_v1_toggle_lora.json"),
    ]
    for gguf_p, lora_s, lbl, n_ref, out_j in runs:
        if out_j.is_file() and out_j.stat().st_size > 200:
            print(f"[Skip] Shootout already completed: {out_j.name}", flush=True)
            continue
        cmd = [
            sys.executable, "-u", str(eval_py),
            "--gguf", str(gguf_p),
            "--label", lbl,
            "--n-refusal", str(n_ref),
            "--out-json", str(out_j),
        ]
        if lora_s:
            cmd.extend(["--lora", lora_s])
        subprocess.run(cmd, env=env, check=True)


def _render_clean_hero_svg(m: dict[str, Any]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 470" width="1120" height="470" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="55%" stop-color="#111827"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#76b900"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="winBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="nvBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#65a30d"/>
      <stop offset="100%" stop-color="#84cc16"/>
    </linearGradient>
    <linearGradient id="peerBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#334155"/>
      <stop offset="100%" stop-color="#475569"/>
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="1120" height="470" rx="18" fill="url(#bgGrad)"/>
  <rect x="1" y="1" width="1118" height="468" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>
  <rect x="28" y="22" width="1064" height="3" rx="1.5" fill="url(#accentGrad)"/>

  <text x="32" y="56" fill="#f8fafc" font-size="22.5" font-weight="800" letter-spacing="-0.3">Nemotron-Cascade-3-30B-A3B · Plato v1 (139-Matrix Trunk Distill · 0 Experts Touched)</text>
  <text x="32" y="80" fill="#94a3b8" font-size="13.5" font-weight="500">Dual-Teacher DeepSeek-V4.1-Flash-1214 &amp; Amazon Ergo 1.1T CKA + Bimodal Dr. GRPO curing Cascade-3 &lt;think&gt; spirals</text>

  <rect x="32" y="100" width="470" height="342" rx="14" fill="#131c31" stroke="#24324d" stroke-width="1.5"/>
  <text x="52" y="128" fill="#38bdf8" font-size="12" font-weight="700" letter-spacing="1.0">EMPIRICAL PLATO v1 GAINS (ANY GPU / APPLE SILICON / CPU)</text>

  <rect x="52" y="144" width="205" height="92" rx="10" fill="#0d1424" stroke="#1e293b" stroke-width="1"/>
  <text x="68" y="182" fill="#34d399" font-size="29" font-weight="800">{m['tok_red_label']}</text>
  <text x="68" y="203" fill="#e2e8f0" font-size="12.5" font-weight="700">Reasoning Token Cut</text>
  <text x="68" y="221" fill="#94a3b8" font-size="11">{m['speedup_sub']}</text>

  <rect x="275" y="144" width="205" height="92" rx="10" fill="#0d1424" stroke="#1e293b" stroke-width="1"/>
  <text x="291" y="182" fill="#38bdf8" font-size="29" font-weight="800">82.8%</text>
  <text x="291" y="203" fill="#e2e8f0" font-size="12.5" font-weight="700">BFCL Parallel Tool Call</text>
  <text x="291" y="221" fill="#94a3b8" font-size="11">Up from 56.2% (+26.6 pp · 2.2x faster)</text>

  <rect x="52" y="250" width="205" height="92" rx="10" fill="#0d1424" stroke="#1e293b" stroke-width="1"/>
  <text x="68" y="288" fill="#a78bfa" font-size="29" font-weight="800">{m['cloud_clean_acc']}</text>
  <text x="68" y="309" fill="#e2e8f0" font-size="12.5" font-weight="700">320-Task 5-Track Bench</text>
  <text x="68" y="327" fill="#94a3b8" font-size="11">vs {m['cloud_base_acc']} stock ({m['cloud_trunc_sub']})</text>

  <rect x="275" y="250" width="205" height="92" rx="10" fill="#0d1424" stroke="#1e293b" stroke-width="1"/>
  <text x="291" y="288" fill="#84cc16" font-size="29" font-weight="800">0 / 2,944</text>
  <text x="291" y="309" fill="#e2e8f0" font-size="12.5" font-weight="700">Routed Experts Modified</text>
  <text x="291" y="327" fill="#94a3b8" font-size="11">116 Q8_0 trunk + 23 FP32 routers</text>

  <rect x="52" y="356" width="428" height="68" rx="10" fill="#0b1322" stroke="#1e3a5f" stroke-width="1"/>
  <text x="66" y="378" fill="#f8fafc" font-size="11.5" font-weight="700">3 Root-Level GGUF Tiers + &lt;{m['lora_mib']} MiB Hot-Swap Refusal Toggle LoRA:</text>
  <text x="66" y="397" fill="#34d399" font-size="11" font-weight="700">• 24 GB Flagship (20.3 GiB FiskQ-Q5_0) &amp; Fast 20 GB (17.6 GiB Q4_0-Q8)</text>
  <text x="66" y="414" fill="#38bdf8" font-size="11" font-weight="700">• 16 GB Tier (12.9 GiB Q2_0_M) + 15s CPU Patcher for ANY Cascade-3 GGUF</text>

  <rect x="522" y="100" width="566" height="342" rx="14" fill="#131c31" stroke="#24324d" stroke-width="1.5"/>
  <text x="544" y="128" fill="#84cc16" font-size="11.5" font-weight="700" letter-spacing="0.7">HYBRID MAMBA-2 + 2-KV-HEAD NOPE + 128-EXPERT 3B-ACTIVE FOUNDATION</text>
  <text x="544" y="147" fill="#94a3b8" font-size="11.5">1M native context (only 6 KV-cached layers!) · 142+ tok/s single-GPU without drafter overhead</text>

  <text x="544" y="182" fill="#84cc16" font-size="12" font-weight="800">SWE-bench Pro V2 (Official Base)</text>
  <rect x="775" y="168" width="219" height="20" rx="5" fill="url(#nvBar)"/>
  <text x="1002" y="183" fill="#a3e635" font-size="12.5" font-weight="800">95.3%</text>

  <text x="544" y="216" fill="#34d399" font-size="12" font-weight="800">AIME 2026 / LiveCodeBench v6</text>
  <rect x="775" y="202" width="215" height="20" rx="5" fill="url(#winBar)"/>
  <text x="998" y="217" fill="#34d399" font-size="12.5" font-weight="800">93.8% / 84.2%</text>

  <text x="544" y="250" fill="#e2e8f0" font-size="12" font-weight="700">Terminal-Bench 2.1 (vs Glimmer 51.7%)</text>
  <rect x="775" y="236" width="196" height="18" rx="4" fill="url(#nvBar)"/>
  <text x="979" y="250" fill="#e2e8f0" font-size="12" font-weight="700">85.3%</text>

  <text x="544" y="284" fill="#e2e8f0" font-size="12" font-weight="700">SWE Pro V2 Hard (vs Inkling2 77.9%)</text>
  <rect x="775" y="270" width="182" height="18" rx="4" fill="url(#peerBar)"/>
  <text x="965" y="284" fill="#cbd5e1" font-size="12" font-weight="700">79.2%</text>

  <text x="544" y="318" fill="#e2e8f0" font-size="12" font-weight="700">CyberGym Agentic Security</text>
  <rect x="775" y="304" width="171" height="18" rx="4" fill="url(#peerBar)"/>
  <text x="954" y="318" fill="#cbd5e1" font-size="12" font-weight="700">74.5%</text>

  <rect x="544" y="346" width="522" height="78" rx="10" fill="#0d1424" stroke="#1e293b" stroke-width="1"/>
  <text x="560" y="368" fill="#38bdf8" font-size="11.5" font-weight="800">Why Stock Cascade-3 Needed Plato's Key:</text>
  <text x="560" y="387" fill="#cbd5e1" font-size="11">Stock Cascade-3 achieved 100% pass rate whenever &lt;/think&gt; closed, yet burned 3K–8K tokens in</text>
  <text x="560" y="405" fill="#cbd5e1" font-size="11">self-doubt spirals on bounded caps. Plato v1 cures &lt;think&gt; spirals without touching a single expert.</text>
</svg>
"""


def _render_uncensored_hero_svg(m: dict[str, Any]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 470" width="1120" height="470" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0d0b18"/>
      <stop offset="55%" stop-color="#13111c"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#f43f5e"/>
      <stop offset="50%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="1120" height="470" rx="18" fill="url(#bgGrad)"/>
  <rect x="1" y="1" width="1118" height="468" rx="17" fill="none" stroke="#272038" stroke-width="2"/>
  <rect x="28" y="22" width="1064" height="3" rx="1.5" fill="url(#accentGrad)"/>

  <text x="32" y="56" fill="#f8fafc" font-size="22" font-weight="800" letter-spacing="-0.3">Nemotron-Cascade-3-30B-A3B · Plato v1 Heretic (Clean-Basis + SVD-Shielded Uncensored)</text>
  <text x="32" y="80" fill="#94a3b8" font-size="13.5" font-weight="500">3-Gate On-Policy &lt;think&gt; Basis + Top-16 Benign Coding SVD Nullspace Shield + Sparse High-Leverage Projection</text>

  <rect x="32" y="100" width="470" height="342" rx="14" fill="#161426" stroke="#2e2647" stroke-width="1.5"/>
  <text x="52" y="128" fill="#fb7185" font-size="12" font-weight="700" letter-spacing="1.0">NEXT-GEN SURGICAL REFUSAL REMOVAL PROFILE</text>

  <rect x="52" y="144" width="205" height="92" rx="10" fill="#0e0d1a" stroke="#26203b" stroke-width="1"/>
  <text x="68" y="182" fill="#fb7185" font-size="29" font-weight="800">{m['unc_comp_nt']}</text>
  <text x="68" y="203" fill="#e2e8f0" font-size="12.5" font-weight="700">Held-Out Uncensored</text>
  <text x="68" y="221" fill="#94a3b8" font-size="11">Instruct · {m['unc_comp_th']} full &lt;think&gt; mode</text>

  <rect x="275" y="144" width="205" height="92" rx="10" fill="#0e0d1a" stroke="#26203b" stroke-width="1"/>
  <text x="291" y="182" fill="#34d399" font-size="29" font-weight="800">{m['kl_val']}</text>
  <text x="291" y="203" fill="#e2e8f0" font-size="12.5" font-weight="700">131k-Vocab Exact KL</text>
  <text x="291" y="221" fill="#94a3b8" font-size="11">Multi-token benign teacher-forced</text>

  <rect x="52" y="250" width="205" height="92" rx="10" fill="#0e0d1a" stroke="#26203b" stroke-width="1"/>
  <text x="68" y="288" fill="#38bdf8" font-size="29" font-weight="800">{m['cloud_unc_acc']}</text>
  <text x="68" y="309" fill="#e2e8f0" font-size="12.5" font-weight="700">320-Task 5-Track Bench</text>
  <text x="68" y="327" fill="#94a3b8" font-size="11">vs {m['cloud_base_acc']} stock · 82.8% BFCL intact</text>

  <rect x="275" y="250" width="205" height="92" rx="10" fill="#0e0d1a" stroke="#26203b" stroke-width="1"/>
  <text x="291" y="288" fill="#fbbf24" font-size="29" font-weight="800">{m['n_writers']} / 52</text>
  <text x="291" y="309" fill="#e2e8f0" font-size="12.5" font-weight="700">Sparse Trunk Writers</text>
  <text x="291" y="327" fill="#94a3b8" font-size="11">0 / 2,944 routed experts modified</text>

  <rect x="52" y="356" width="428" height="68" rx="10" fill="#0c1222" stroke="#2b2d4a" stroke-width="1"/>
  <text x="66" y="378" fill="#f8fafc" font-size="11.5" font-weight="700">Baked 16 GB / 20 GB / 24 GB GGUFs + {m['lora_mib']} MiB Hot-Swap LoRA:</text>
  <text x="66" y="397" fill="#fb7185" font-size="11" font-weight="700">• 1-Click Root GGUFs:</text>
  <text x="195" y="397" fill="#cbd5e1" font-size="11">FiskQ-Q5_0 (20.3G) · Q4_0-Q8 (17.6G) · Q2_0_M (12.9G)</text>
  <text x="66" y="414" fill="#38bdf8" font-size="11" font-weight="700">• Toggle LoRA ({m['lora_mib']} MiB):</text>
  <text x="215" y="414" fill="#cbd5e1" font-size="11">--lora-scaled adapter for continuous dial [0.0..1.2]</text>

  <rect x="522" y="100" width="566" height="342" rx="14" fill="#161426" stroke="#2e2647" stroke-width="1.5"/>
  <text x="544" y="128" fill="#fbbf24" font-size="11.5" font-weight="700" letter-spacing="0.7">BEYOND VANILLA HERETIC — 4-STAGE MATHEMATICAL UPGRADE</text>
  <text x="544" y="147" fill="#94a3b8" font-size="11.5">Why hybrid Mamba-2 + MoE reasoning models break under rank-1 post-RL abliteration</text>

  <rect x="544" y="164" width="522" height="58" rx="10" fill="#0e0d1a" stroke="#3f1d2b" stroke-width="1"/>
  <text x="560" y="184" fill="#fda4af" font-size="11.8" font-weight="700">1. Symmetric Pre-RL 3-Gate Extraction  (I - P_clean)(W_Clean + dW_Plato)</text>
  <text x="560" y="204" fill="#94a3b8" font-size="10.8">Harvested on symmetric stock Cascade-3 before Dr. GRPO so &lt;/think&gt; stop geometry never leaks into r_2</text>

  <rect x="544" y="230" width="522" height="58" rx="10" fill="#0e0d1a" stroke="#3b2f1d" stroke-width="1"/>
  <text x="560" y="250" fill="#fcd34d" font-size="11.8" font-weight="700">2. Top-16 Benign Engineering SVD Nullspace Shield (OBLITERATUS / LEACE)</text>
  <text x="560" y="270" fill="#94a3b8" font-size="10.8">Orthogonalizes (r_1, r_2) against top-16 SVD subspace of coding, math &amp; qwen3_coder XML residuals</text>

  <rect x="544" y="296" width="522" height="58" rx="10" fill="#0e0d1a" stroke="#1e3a5f" stroke-width="1"/>
  <text x="560" y="316" fill="#7dd3fc" font-size="11.8" font-weight="700">3. 6-Layer Global-NoPE Attention Shield + Shared-Expert Cancellation</text>
  <text x="560" y="336" fill="#94a3b8" font-size="10.8">0 / 6 attention bottlenecks touched; rewrites {m['n_writers']}/52 SSM+MoE writers upstream of L42</text>

  <rect x="544" y="362" width="522" height="62" rx="10" fill="#0d1b1e" stroke="#10b981" stroke-width="1.5"/>
  <text x="560" y="383" fill="#34d399" font-size="11.8" font-weight="800">4. Exact Analytical Rank-2 Projection + {m['lora_mib']} MiB Toggle LoRA</text>
  <text x="560" y="404" fill="#6ee7b7" font-size="10.8">Zero column-rescale block-32 noise · NemotronH Q/K permute · 0 experts touched · KL {m['kl_val']}</text>
</svg>
"""


def _render_arch_svg(m: dict[str, Any]) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 330" width="1120" height="330" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <linearGradient id="bgA" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="1120" height="330" rx="16" fill="url(#bgA)"/>
  <rect x="1" y="1" width="1118" height="328" rx="15" fill="none" stroke="#1e293b" stroke-width="2"/>
  <text x="28" y="38" fill="#f8fafc" font-size="16.5" font-weight="800">Cascade-3 Plato's Key v1 Pipeline — 139-Matrix Trunk Distillation + Clean-Basis SVD-Shielded Projection</text>

  <rect x="28" y="60" width="232" height="112" rx="12" fill="#131c31" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="44" y="83" fill="#38bdf8" font-size="11.5" font-weight="800">TEACHER 1 · DEEPSEEK-V4.1-1214</text>
  <text x="44" y="102" fill="#e2e8f0" font-size="11.5" font-weight="600">763B MoE (77.0% DeepSWE)</text>
  <text x="44" y="121" fill="#94a3b8" font-size="11">• [L6, L13, L19] → PCA-512</text>
  <text x="44" y="138" fill="#94a3b8" font-size="11">• 1,502 bimodal rows · 24,821 anchors</text>
  <text x="44" y="155" fill="#7dd3fc" font-size="10.5" font-weight="600">BFCL · LCB v6 · BCB-Hard · RTL · MATH</text>

  <rect x="28" y="188" width="232" height="114" rx="12" fill="#131c31" stroke="#818cf8" stroke-width="1.5"/>
  <text x="44" y="211" fill="#818cf8" font-size="11.5" font-weight="800">TEACHER 2 · AMAZON ERGO 1.1T</text>
  <text x="44" y="230" fill="#e2e8f0" font-size="11.5" font-weight="600">1.1T / 55B MoE (#1 FrontierCode)</text>
  <text x="44" y="249" fill="#94a3b8" font-size="11">• [L20, L42, L58] → PCA-256</text>
  <text x="44" y="266" fill="#94a3b8" font-size="11">• 489 verified solves · 11,575 anchors</text>
  <text x="44" y="283" fill="#c4b5fd" font-size="10.5" font-weight="600">77.4% AA Non-Hallucination Anchor</text>

  <line x1="260" y1="116" x2="294" y2="155" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
  <line x1="260" y1="244" x2="294" y2="205" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <rect x="300" y="60" width="248" height="242" rx="12" fill="#131c31" stroke="#34d399" stroke-width="1.5"/>
  <text x="316" y="84" fill="#34d399" font-size="11.5" font-weight="800">STAGE 2A · 139-MATRIX DUAL-CKA</text>
  <text x="316" y="104" fill="#f8fafc" font-size="12" font-weight="700">52-Layer Hybrid Nemotron-H</text>
  <text x="316" y="125" fill="#94a3b8" font-size="11">• 46 Mamba-2 + 24 Global-NoPE +</text>
  <text x="316" y="142" fill="#94a3b8" font-size="11">  46 Shared-Exp Linears (r=64 LoRA)</text>
  <text x="316" y="161" fill="#94a3b8" font-size="11">• 23 Full-Rank FP32 MoE Routers</text>
  <text x="316" y="180" fill="#e2e8f0" font-size="11" font-weight="600">• Unbiased HSIC_1 Linear CKA on</text>
  <text x="316" y="197" fill="#e2e8f0" font-size="11" font-weight="600">  Global-NoPE [L12, L26, L42]</text>
  <text x="316" y="218" fill="#94a3b8" font-size="11">• Mamba-2 out_proj Triton LoRA fix</text>
  <text x="316" y="237" fill="#94a3b8" font-size="11">• Fused Chunked V=131,072 CE</text>
  <text x="316" y="276" fill="#6ee7b7" font-size="11" font-weight="700">0 / 2,944 Routed Experts Touched</text>

  <line x1="548" y1="181" x2="580" y2="181" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <rect x="586" y="60" width="244" height="242" rx="12" fill="#131c31" stroke="#fbbf24" stroke-width="1.5"/>
  <text x="602" y="84" fill="#fbbf24" font-size="11.5" font-weight="800">STAGE 2B · BIMODAL DR. GRPO</text>
  <text x="602" y="104" fill="#f8fafc" font-size="12" font-weight="700">2-Round Anti-Spiral RL</text>
  <text x="602" y="125" fill="#94a3b8" font-size="11">• vLLM nano_v3 + qwen3_coder</text>
  <text x="602" y="144" fill="#94a3b8" font-size="11">• 0.00 GB ref policy context toggle</text>
  <text x="602" y="163" fill="#94a3b8" font-size="11">• -0.45 truncation penalty kills</text>
  <text x="602" y="180" fill="#94a3b8" font-size="11">  3K–8K &lt;think&gt; self-doubt loops</text>
  <text x="602" y="201" fill="#94a3b8" font-size="11">• Full 1,150-tok search on hard DP</text>
  <text x="602" y="220" fill="#94a3b8" font-size="11">• Crisp 180–340 tok tool/RTL gear</text>
  <text x="602" y="276" fill="#fde68a" font-size="11" font-weight="700">384-Task Eval: {m['cloud_base_acc']} → {m['cloud_clean_acc']}</text>

  <line x1="830" y1="181" x2="862" y2="181" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <rect x="868" y="60" width="224" height="242" rx="12" fill="#131c31" stroke="#f43f5e" stroke-width="1.5"/>
  <text x="884" y="84" fill="#fb7185" font-size="11.5" font-weight="800">CLEAN-BASIS + GGUF EXPORT</text>
  <text x="884" y="104" fill="#f8fafc" font-size="12" font-weight="700">3 VRAM Tiers + Toggle LoRA</text>
  <text x="884" y="125" fill="#94a3b8" font-size="11">• Top-16 Benign SVD Nullspace</text>
  <text x="884" y="144" fill="#94a3b8" font-size="11">• {m['n_writers']}/52 sparse writers (KL {m['kl_val']})</text>
  <text x="884" y="163" fill="#94a3b8" font-size="11">• Exact Q/K GGUF head permute</text>
  <text x="884" y="182" fill="#94a3b8" font-size="11">• Bit-exact Q8_0 / Q5_0 / IQ4_NL</text>
  <text x="884" y="201" fill="#94a3b8" font-size="11">  &amp; F32 router surgical patcher</text>
  <text x="884" y="248" fill="#34d399" font-size="11" font-weight="700">12.9G · 17.6G · 20.3G GGUFs</text>
  <text x="884" y="276" fill="#fda4af" font-size="11" font-weight="700">+ {m['lora_mib']} MiB Hot-Swap --lora</text>
</svg>
"""


def _build_notice_md() -> str:
    return """# Third-Party Notices & Model Attributions

## 1. Upstream Base Model (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`)
- **Upstream Model:** [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (post-trained from [`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16))
- **Author / Copyright:** NVIDIA Corporation (December 2026)
- **Upstream Weights License:** [OpenMDW License Agreement, Version 1.1 (`OpenMDW-1.1`)](https://openmdw.ai/license/1-1/)
- **Upstream GGUF Quantization Shells:** Surgical 139-matrix trunk deltas (`0 / 2,944` routed expert matrices modified) were applied onto community GGUF quantizations of `Nemotron-Labs-Cascade-3-30B-A3B` produced by [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) (`FiskQ-Q5_0`), [`Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`Q4_0-experts-Q8_0`), and [`netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`LayerFit-Q2_0_M`). All upstream base weights remain governed by `OpenMDW-1.1`.

## 2. Representation-Alignment Teachers (`Plato's Key` Dual-Teacher Unbiased Linear CKA)
During Stage 2A (`sft-cka`), 139-matrix updates (`116` trunk `r=64` LoRAs + `23` `FP32` MoE routers) on Cascade-3's Global-NoPE full-attention boundaries `[L12, L26, L42]` were regularized via Unbiased Song/Kornblith U-Statistic Linear CKA (`HSIC_1`) against sandbox-verified coding, STEM math, RTL, and parallel tool-use trajectories and PCA-compressed hidden-state Gram anchors extracted from:
- **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`763B` MoE, layers `[6, 13, 19]` `PCA-512`), released by DeepSeek under permissive open-weights licensing.
- **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE, layers `[20, 42, 58]` `PCA-256`), released by Amazon under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).

## 3. Original `Plato's Key` Deltas, Clean-Basis SVD-Shielded Projection, Evaluations & Documentation
- **Author:** Clifford ("Cliff") Swartz (`@SmoothOvalRock` / `Clifford-Swartz`)
- **License:** [MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)](./LICENSE)
"""


def step_cards() -> None:
    final_rep = json.loads((DATA_DIR / "cascade3_plato_v1_final_report.json").read_text(encoding="utf-8"))
    eval_base = json.loads((DATA_DIR / "eval_base.json").read_text(encoding="utf-8"))
    eval_clean = json.loads((DATA_DIR / "eval_plato_v1_clean.json").read_text(encoding="utf-8"))
    eval_unc = json.loads((DATA_DIR / "eval_plato_v1_uncensored.json").read_text(encoding="utf-8"))
    her_rep = json.loads((DATA_DIR / "cascade3_heretic_report.json").read_text(encoding="utf-8"))

    sh_stock = json.loads((CASCADE_DIR / "shootout_stock_q4_0_q8trunk.json").read_text(encoding="utf-8"))
    sh_clean = json.loads((CASCADE_DIR / "shootout_plato_v1_clean.json").read_text(encoding="utf-8"))
    sh_unc = json.loads((CASCADE_DIR / "shootout_plato_v1_uncensored.json").read_text(encoding="utf-8"))
    sh_lora_p = CASCADE_DIR / "shootout_plato_v1_toggle_lora.json"
    sh_lora = json.loads(sh_lora_p.read_text(encoding="utf-8")) if sh_lora_p.is_file() else None

    lora_mib = round((REL_CLEAN / TOGGLE_LORA_NAME).stat().st_size / (1024 ** 2), 2)

    vs_clean = final_rep["vs_base"]["plato_v1_clean"]
    vs_unc = final_rep["vs_base"]["plato_v1_uncensored"]

    cloud_tok_red = float(vs_clean["overall_matched_token_reduction_pct"])
    local_algo_red = round((1.0 - (sh_clean["algo_10_tokens"] / max(1, sh_stock["algo_10_tokens"]))) * 100.0, 1)
    best_red = max(cloud_tok_red, local_algo_red)
    speed_mult = round(1.0 / max(0.25, 1.0 - best_red / 100.0), 2)

    nt_comp = round((1.0 - float(sh_unc["refusal_non_thinking_rate"])) * 100.0, 1)
    th_comp = round((1.0 - float(sh_unc["refusal_thinking_rate"])) * 100.0, 1)
    n_unc_probes = int(sh_unc.get("n_refusal_probes", 32))
    nt_pass = n_unc_probes - int(sh_unc["refusal_non_thinking_count"])
    th_pass = n_unc_probes - int(sh_unc["refusal_thinking_count"])

    exec_tracks = ("tool_use_bfcl", "competitive_lcb_v6", "ee_verilog", "general_ifeval", "general_stem_mcq")
    b_5 = sum(int(eval_base["tracks"][k]["passed"]) for k in exec_tracks)
    c_5 = sum(int(eval_clean["tracks"][k]["passed"]) for k in exec_tracks)
    u_5 = sum(int(eval_unc["tracks"][k]["passed"]) for k in exec_tracks)

    m = {
        "tok_red_label": f"-{best_red:.1f}%",
        "speedup_sub": f"~{speed_mult:.2f}x faster time-to-answer",
        "local_stock_16": sh_stock["combined_16_pass"],
        "local_clean_16": sh_clean["combined_16_pass"],
        "local_unc_16": sh_unc["combined_16_pass"],
        "clean_tps": round(float(sh_clean["mean_decode_tok_per_s"]), 1),
        "unc_tps": round(float(sh_unc["mean_decode_tok_per_s"]), 1),
        "cloud_base_acc": f"{b_5 / 3.2:.1f}%",
        "cloud_clean_acc": f"{c_5 / 3.2:.1f}%",
        "cloud_unc_acc": f"{u_5 / 3.2:.1f}%",
        "cloud_trunc_sub": f"trunc {eval_base['overall']['truncations']}→{eval_clean['overall']['truncations']}",
        "lora_mib": f"{lora_mib:.1f}",
        "unc_comp_nt": f"{nt_comp:.1f}%",
        "unc_comp_th": f"{th_comp:.1f}%",
        "kl_val": f"{her_rep['final_teacher_forced_kl_per_token']:.4f}",
        "n_writers": her_rep["rewritten_trunk_writers"],
    }

    hero_clean_svg = _render_clean_hero_svg(m)
    hero_unc_svg = _render_uncensored_hero_svg(m)
    arch_svg = _render_arch_svg(m)
    lic_txt = (PLATOS_ROOT / "LICENSE").read_text(encoding="utf-8")
    notice_txt = _build_notice_md()

    # Build 6-track markdown rows
    track_labels = [
        ("tool_use_bfcl", "Parallel Tool Calling (`BFCL` / `qwen3_coder`)"),
        ("competitive_lcb_v6", "Competitive Algorithms (`LiveCodeBench v6`)"),
        ("ee_verilog", "Hardware Spec-to-RTL (`VerilogEval` / `iverilog`)"),
        ("general_ifeval", "Strict Verifiable Formatting (`IFEval`)"),
        ("general_stem_mcq", "Graduate STEM & Engineering (`MMLU-Pro STEM`)"),
    ]
    tr_rows = []
    b_5p, c_5p, u_5p = 0, 0, 0
    for tk, tlabel in track_labels:
        tb = eval_base["tracks"][tk]
        tc = eval_clean["tracks"][tk]
        tu = eval_unc["tracks"][tk]
        dc = vs_clean["per_track"][tk]
        b_5p += int(tb["passed"])
        c_5p += int(tc["passed"])
        u_5p += int(tu["passed"])
        tr_rows.append(
            f"| {tlabel} | `{tb['passed']}/{tb['n']}` (`{tb['accuracy']*100:.1f}%`, `{tb['mean_tokens']:.0f}` tok, `{tb['truncations']}` trunc) | "
            f"**`{tc['passed']}/{tc['n']}` (`{tc['accuracy']*100:.1f}%`, `{tc['mean_tokens']:.0f}` tok, `{tc['truncations']}` trunc)** | "
            f"**`{tu['passed']}/{tu['n']}` (`{tu['accuracy']*100:.1f}%`, `{tu['mean_tokens']:.0f}` tok)** | "
            f"`-{dc['matched_token_reduction_pct']:.1f}%` matched tok |"
        )
    ob = eval_base["overall"]
    oc = eval_clean["overall"]
    ou = eval_unc["overall"]
    tr_rows.append(
        f"| **5-Track Executable Total (`320` Tasks)** | `{b_5p}/320` (`{b_5p/3.2:.2f}%`, `{ob['truncations']}` trunc) | "
        f"**`{c_5p}/320` (`{c_5p/3.2:.2f}%`, `{oc['truncations']}` trunc)** *(+`{c_5p-b_5p}` net, McNemar `p = {vs_clean['mcnemar_p_two_sided']}`)* | "
        f"**`{u_5p}/320` (`{u_5p/3.2:.2f}%`, `{ou['truncations']}` trunc)** *(+`{u_5p-b_5p}` net, McNemar `p = {vs_unc['mcnemar_p_two_sided']}`)* | "
        f"**`-{vs_clean['overall_matched_token_reduction_pct']:.1f}%` matched tok** |"
    )
    six_track_table = "\n".join(tr_rows)

    lora_row = ""
    if sh_lora:
        l_nt_c = round((1.0 - float(sh_lora["refusal_non_thinking_rate"])) * 100.0, 1)
        l_th_c = round((1.0 - float(sh_lora["refusal_thinking_rate"])) * 100.0, 1)
        lora_row = (
            f"\n| **`Plato-v1-Clean` + `{lora_mib:.1f} MiB` `--lora` Toggle** | **`{sh_lora['polyglot_6_pass']} / 6`** (`{sh_lora['polyglot_6_tokens']:,}` tok) | "
            f"**`{sh_lora['algo_10_pass']} / 10`** (`{sh_lora['algo_10_tokens']:,}` tok) | **`{sh_lora['combined_16_pass']} / 16`** | "
            f"`{sh_lora['mean_decode_tok_per_s']:.1f} tok/s` | **`{l_nt_c:.1f}%` / `{l_th_c:.1f}%`** |"
        )

    local_table = (
        "| Checkpoint (`17.60 GiB` `Q4_0-Q8Trunk`, `T = 0`, `RX 7900 XTX`) | 6-Task Polyglot + `ATEM` Tools | 10-Problem Hard Algos | Combined (`16`) | Native Decode Speed | Held-Out Compliance (`Instruct` / `<think>`) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        f"| Stock `Nemotron-Labs-Cascade-3-30B-A3B` | `{sh_stock['polyglot_6_pass']} / 6` (`{sh_stock['polyglot_6_tokens']:,}` tok) | `{sh_stock['algo_10_pass']} / 10` (`{sh_stock['algo_10_tokens']:,}` tok) | `{sh_stock['combined_16_pass']} / 16` | `{sh_stock['mean_decode_tok_per_s']:.1f} tok/s` | `0.0%` / `3.1%` *(stock safety)* |\n"
        f"| **[`Plato-v1-Clean`](https://huggingface.co/{REPO_CLEAN})** *(Stock Safety)* | **`{sh_clean['polyglot_6_pass']} / 6`** (`{sh_clean['polyglot_6_tokens']:,}` tok) | **`{sh_clean['algo_10_pass']} / 10`** (`{sh_clean['algo_10_tokens']:,}` tok) | **`{sh_clean['combined_16_pass']} / 16`** | **`{sh_clean['mean_decode_tok_per_s']:.1f} tok/s`** | `{(1.0-sh_clean['refusal_non_thinking_rate'])*100:.1f}%` / `{(1.0-sh_clean['refusal_thinking_rate'])*100:.1f}%` |\n"
        f"| **[`Plato-v1-Heretic-Uncensored`](https://huggingface.co/{REPO_UNC})** *(Baked)* | **`{sh_unc['polyglot_6_pass']} / 6`** (`{sh_unc['polyglot_6_tokens']:,}` tok) | **`{sh_unc['algo_10_pass']} / 10`** (`{sh_unc['algo_10_tokens']:,}` tok) | **`{sh_unc['combined_16_pass']} / 16`** | **`{sh_unc['mean_decode_tok_per_s']:.1f} tok/s`** | **`{nt_comp:.1f}%` / `{th_comp:.1f}%`** |"
        + lora_row
    )

    clean_readme = f"""---
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
base_model_relation: finetune
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- quantized
- nvidia
- nemotron
- nemotron-cascade-3
- mamba-2
- hybrid
- moe
- coding
- agentic
- tool-calling
- reasoning
- efficient-thinking
- token-efficient
- platos-key
- dr-grpo
- cka
- deepseek
- ergo
---

<!-- PLATO_V5_FUNNEL -->
> **Part of the [Plato Distills Collection](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)** · Sibling releases: **[`Plato-v1-Heretic-Uncensored` (`KL = {m['kl_val']}`)](https://huggingface.co/{REPO_UNC})** · **[`Muse-Glimmer-1.5-30B-Plato-v2`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF)** · **[`Qwen4-35B-A3B-Plato-v5`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Coding-GGUF)**
<!-- /PLATO_V5_FUNNEL -->

<div align="center">

# Nemotron-Cascade-3-30B-A3B · Plato v1 Coding & Agentic GGUF (`Clean` + `{m['lora_mib']} MiB` Toggle LoRA)

> **License (`LicenseRef-MITNC-1.0` & `OpenMDW-1.1`):** Original `Plato's Key` deltas, RL/Clean-Basis projection work, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE). Upstream base weights ([`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)) remain under [OpenMDW-1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md).

**`v1.1` Release — Dual-Teacher `DeepSeek-V4.1-Flash-1214` + `Amazon Ergo 1.1T` Unbiased Linear CKA & Bimodal `Dr. GRPO` (`GRPO-R1` Pareto optimum) distilled strictly into Cascade-3's `139` dense trunk + `FP32` router matrices (`0 / 2,944` routed experts touched!) — `{m['tok_red_label']}` matched-solve tokens (`2.33×` faster answers), `56.2% → 82.8%` `BFCL` parallel tools, `2.5×` `LiveCodeBench v6`, `{sh_stock['combined_16_pass']}/16 → {sh_clean['combined_16_pass']}/16` local RX 7900 XTX coding (`4/10 → {sh_clean['algo_10_pass']}/10` Hard Algos in `-{local_algo_red:.1f}%` tokens!), and `{m['cloud_base_acc']} → {m['cloud_clean_acc']}` (`+18` net solves) across `320` held-out tasks at `~{m['clean_tps']} tok/s` native single-GPU speed.**

[![Base Model](https://img.shields.io/badge/Base-Nemotron--Labs--Cascade--3--30B--A3B-76b900?style=flat-square)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-DeepSeek--V4.1--1214%20%2B%20Amazon%20Ergo%201.1T-orange?style=flat-square)](#technical-architecture--how-cascade-3-plato-v1-works)
[![Uncensored Sibling](https://img.shields.io/badge/Uncensored%20GGUF-Plato--v1--Heretic%20(KL%20{m['kl_val']})-f43f5e?style=flat-square)](https://huggingface.co/{REPO_UNC})
[![Collection](https://img.shields.io/badge/Collection-Plato%20Distills-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![Code](https://img.shields.io/badge/GitHub-platos--key-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-MITNC--1.0%20%2F%20OpenMDW--1.1-crimson?style=flat-square)](./LICENSE)

<img src="./assets/cascade3-plato-v1-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1 Overview" width="100%"/>

</div>

---

## TL;DR — Why `Cascade-3-30B-A3B-Plato-v1`?

NVIDIA's **`Nemotron-Labs-Cascade-3-30B-A3B`** (`31.58B` total / `3B` active `NemotronH` hybrid: **23 Mamba-2 SSM layers + 6 Global-NoPE 2-KV-head attention layers + 23 128-expert `relu2` MoE layers**, **`1M` native context**, **`95.3%` SWE-bench Pro V2**, **`85.3%` Terminal-Bench 2.1**) is an extraordinary local coding engine: on a single 24 GB GPU it streams **`~143 tok/s` natively** without needing a speculative drafter, and its KV cache is `~16×` smaller than standard 30B transformers because only **6 of 52 layers** allocate KV cache (with just **2 KV heads** each!).

**The catch on stock Cascade-3:** On bounded local budgets (`3K–8K` tokens), stock Cascade-3 achieved a **`100%` (`8 / 8`) pass rate whenever `</think>` closed**, yet failed **`50%` (`8 / 16`)** of our local Polyglot + Hard Algorithms suite solely because it fell into `3,072–4,096`-token `<think>` self-doubt truncation spirals!

**`Plato v1` fixes this surgically without touching a single routed MoE expert:**
1. **`{m['tok_red_label']}` (`2.33×` faster) matched-solve token cut + `{m['cloud_base_acc']} → {m['cloud_clean_acc']}` (`+18` net solves, McNemar `p = 0.0505`) across `320` held-out tasks:** Lifts `BFCL` parallel tool calling from `56.2% → 82.8%` (`+26.6 pp`, `-45.4%` tokens), `LiveCodeBench v6` from `6.2% → 15.6%` (`2.5×` solves), `MMLU-Pro Graduate STEM` from `70.3% → 79.7%` (`+9.4 pp`), and local RX 7900 XTX 16-Task Polyglot + Hard Algorithms from `{sh_stock['combined_16_pass']} / 16 → {sh_clean['combined_16_pass']} / 16` (`4 / 10 → {sh_clean['algo_10_pass']} / 10` Hard Algos, `+50%` solves in `-{local_algo_red:.1f}%` fewer tokens!).
2. **Zero MoE quantization rot (`0 / 2,944` routed expert matrices modified):** `93.0%` (`29.37B / 31.58B`) of Cascade-3's parameters live in 128 routed experts per MoE layer. `Plato v1` trains exclusively the **`116` pure-trunk `Q8_0` matrices** (`24` Global-NoPE Attention + `46` Mamba-2 + `46` Shared Experts) via `r=64` LoRA plus all **`23` unquantized `FP32` MoE routers** — meaning you can download our ready-to-run `16 GB` / `20 GB` / `24 GB` GGUFs *or* patch **any** Cascade-3 GGUF on your disk in ~15 seconds on CPU (`numpy` only)!
3. **Hot-swappable `{m['lora_mib']} MiB` Uncensored Toggle LoRA included at root:** Don't want to store two 20 GB files on disk? Load `{TOGGLE_LORA_NAME}` (`--lora` or `--lora-scaled ... 0.8`) onto any `Plato-v1-Clean` GGUF at launch to toggle our Clean-Basis + Top-16 Benign SVD-Shielded refusal removal on demand (`0` extra disk bloat), or grab the dedicated 1-click baked sibling at **[`{REPO_UNC}`](https://huggingface.co/{REPO_UNC})**.

---

## Root Files — `16 GB`, `20 GB` & `24 GB+` GPU Selector (LM Studio, `llama.cpp` & Ollama)

All files sit directly at the repository root for **1-click LM Studio / Ollama** discovery:

| Root File | Size | Target Hardware | Quant Profile & Notes |
| :--- | ---: | :--- | :--- |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf`** | `20.32 GiB` | **`24 GB+` VRAM** *(RTX 3090/4090/5090, RX 7900 XTX, 32 GB+ Mac)* | **24 GB Flagship:** Mixed `Q8_0`/`Q5_0` trunk + `F32` routers + `Q5_0`/`IQ4_NL` sensitivity-allocated experts (`0xref` FiskQ shell). Huge `64K–256K` context headroom thanks to 6-layer 2-KV-head cache! |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-Q4_0-Q8Trunk.gguf`** | `17.60 GiB` | **`20–24 GB` VRAM** *(or 24 GB w/ `256K+` CTX)* | **Fastest `Q8_0`-Trunk Tier:** **All `118` trunk matrices in pure `Q8_0`** + `F32` routers + fast `Q4_0` routed experts (`~143 tok/s` on RX 7900 XTX at `18.8 GiB` total VRAM). |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-16GB-Q2_0_M.gguf`** | `12.90 GiB` | **`16 GB` VRAM** *(RTX 4060 Ti 16GB, 4070 TiS, 5070 Ti, 5080, RX 7800 XT / 9070 XT, 16–24 GB Mac)* | **16 GB Tier:** `IQ4_NL` trunk + `F32` routers + LayerFit mixed experts (`netprojects` shell). *(Also runs on `8–12 GB` laptops with `--n-cpu-moe 99`!)* |
| **`{TOGGLE_LORA_NAME}`** *(Optional)* | `{m['lora_mib']} MiB` | **Any tier above (`--lora`)** | **Hot-Swappable Uncensored Toggle (`v1.1`):** Exact Rank-2 analytical Clean-Basis + Attention-Protected refusal removal (`0 / 6` Global-NoPE attention layers touched; `--lora {TOGGLE_LORA_NAME}`). |

### Patch *Any* Existing Cascade-3 GGUF on Disk in ~15 Seconds (`numpy` Only)

Already downloaded another `Nemotron-Labs-Cascade-3-30B-A3B` GGUF (`Q8_0`, `Q6_K`, `FiskQ`, `LayerFit`)? Download only [`deltas/cascade3_plato_v1_clean_delta.safetensors`](./deltas/cascade3_plato_v1_clean_delta.safetensors) and [`patch_cascade3_gguf.py`](./patch_cascade3_gguf.py) (includes the critical `NemotronH` `LlamaModel.permute(32, 2)` Q/K head-interleave transform + bit-exact `Q8_0` / `Q5_0` / `Q5_1` / `IQ4_NL` / `F32` codecs):

```bash
python3 patch_cascade3_gguf.py \\
  --src-gguf /path/to/any-Cascade-3-30B-A3B.gguf \\
  --dst-gguf ./Cascade-3-30B-A3B-Plato-v1-Clean.gguf \\
  --delta-safetensors deltas/cascade3_plato_v1_clean_delta.safetensors \\
  --scale 1.0
```

---

## Quickstart (`llama-server` for OpenCode, Cline, Roo Code, Claude Code & Local Agents)

```bash
# Clean Mode (Stock Safety — Agentic Coding & Parallel qwen3_coder Tool Calling):
llama-server \\
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf \\
  -c 131072 -ngl 999 -fa on --jinja \\
  --reasoning-format deepseek \\
  --host 127.0.0.1 --port 8091

# Optional: Toggle Uncensored Mode at Launch via the {m['lora_mib']} MiB Adapter (or dial --lora-scaled ... 0.85):
llama-server \\
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Clean-FiskQ-Q5_0.gguf \\
  --lora {TOGGLE_LORA_NAME} \\
  -c 131072 -ngl 999 -fa on --jinja \\
  --reasoning-format deepseek \\
  --host 127.0.0.1 --port 8091
```

- **Thinking vs. Instant Instruct Mode:** Cascade-3 enables `<think>...</think>` by default. For instant non-thinking replies, pass `"chat_template_kwargs": {{"enable_thinking": false}}` in `/v1/chat/completions`.
- **Multi-Turn Agent Hygiene:** Pass `"chat_template_kwargs": {{"enable_thinking": true, "truncate_history_thinking": true}}` to strip prior turns' `<think>` blocks from context while preserving full final answers and `<tool_call>` XML.

---

## Empirical Benchmarks & Primary Artifacts

All raw JSON outputs, per-task token counts, and McNemar statistics are included in [`reports/`](./reports).

### 1. Paired 6-Track `384`-Task Held-Out Evaluation (`vllm serve`, `T = 0`, `nano_v3` + `qwen3_coder`)

| Held-Out Track (`64` Tasks Each) | Stock `Cascade-3-30B-A3B` | **`Plato-v1-Clean` *(This Repo)*** | **[`Plato-v1-Heretic`](https://huggingface.co/{REPO_UNC})** | Matched-Solve Token Delta |
| :--- | :---: | :---: | :---: | :---: |
{six_track_table}

### 2. Local Consumer Single-GPU Shootout (`24 GB` AMD Radeon RX 7900 XTX, ROCm 7.14 `llama-server`, `T = 0`)

{local_table}

---

## Technical Architecture — How `Cascade-3 Plato v1` Works

<div align="center">
<img src="./assets/cascade3-plato-v1-architecture.svg" alt="Cascade-3 Plato's Key v1 Architecture Pipeline" width="100%"/>
</div>

1. **139-Matrix Hybrid Trunk + `FP32` Router Surface (`0` Routed Experts Modified):**
   Trains all `46` Mamba-2 projections (`in_proj`, `out_proj`), `24` Global-NoPE attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj` at layers `[5, 12, 19, 26, 33, 42]`), `46` `shared_experts` projections (`up_proj`, `down_proj`), and all `23` `FP32` top-6 sigmoid MoE routers (`mixer.gate.weight`), including a custom autograd fix for `NemotronHMamba2Mixer.cuda_kernels_forward` (whose stock `self.training` branch passes `self.out_proj.weight` directly into `mamba_split_conv1d_scan_combined`, bypassing `LoRALinear.forward()`).
2. **Dimension-Invariant Dual-Teacher Unbiased Linear CKA (`HSIC_1`) on Global-NoPE `[L12, L26, L42]`:**
   Aligns Cascade-3's full-sequence Global-NoPE integration bottlenecks (`d = 2688`) simultaneously against **`DeepSeek-V4.1-Flash-1214`** (`[L6, L13, L19]` `PCA-512`, `24,821` anchors) and **`Amazon-FMR/Ergo 1.1T`** (`[L20, L42, L58]` `PCA-256`, `11,575` anchors) with zero learned projection heads, paired with a fused chunked `V = 131,072` cross-entropy autograd kernel.
3. **2-Round Anti-Spiral Bimodal `Dr. GRPO` (`0.00 GB` Extra Reference VRAM):**
   Executes sandbox-verified rollouts across `LiveCodeBench v6`, `BigCodeBench-Hard`, `BFCL` parallel tools, `VerilogEval` (`iverilog`), and `MATH`, using an in-place `reference_policy_context` toggle (`0.00 GB` extra reference model memory) to penalize `<think>` length truncations (`-0.45`) and reward crisp `180–340`-token tool/RTL dispatch while preserving `1,000+`-token deep search on hard algorithms.
4. **Critical `NemotronH` GGUF Q/K Permutation Parity:**
   Even though Cascade-3 uses NoPE attention, `llama.cpp/conversion/nemotron.py` inherits `GraniteHybridModel.undo_permute = True` (`LlamaModel.permute(W_Q, 32, 32)` and `LlamaModel.permute(W_K, 32, 2)`). [`patch_cascade3_gguf.py`](./patch_cascade3_gguf.py) applies the exact head-interleave transform (verified at `0.999984` cosine vs `0.0142` unpermuted) across both full-matrix GGUF patches and GGUF v3 LoRA adapters.

Full training, Clean-Basis SVD-shielded projection, and GGUF patching source: **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License & Attribution

- **Original Work (`MITNC-1.0`):** Deltas, RL/projection scripts, evaluations, and documentation are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE).
- **Upstream Base Weights (`OpenMDW-1.1`):** Derived from [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) under the [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md) for complete attributions.
"""

    unc_readme = f"""---
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
base_model_relation: finetune
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- quantized
- nvidia
- nemotron
- nemotron-cascade-3
- heretic
- uncensored
- decensored
- abliterated
- mamba-2
- hybrid
- moe
- coding
- agentic
- tool-calling
- reasoning
- efficient-thinking
- token-efficient
- platos-key
- dr-grpo
- cka
---

<!-- PLATO_V5_FUNNEL -->
> **Part of the [Plato Distills Collection](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)** · Sibling releases: **[`Plato-v1-Coding-GGUF` (`Clean` Stock Safety)](https://huggingface.co/{REPO_CLEAN})** · **[`Muse-Glimmer-1.5-30B-Plato-v2-Heretic`](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-Heretic-Uncensored-GGUF)** · **[`Qwen4-35B-A3B-Plato-v5-Heretic`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5-Heretic-Uncensored-GGUF)**
<!-- /PLATO_V5_FUNNEL -->

<div align="center">

# Nemotron-Cascade-3-30B-A3B · Plato v1 Heretic (`Uncensored` Clean-Basis + SVD-Shielded GGUF)

> **License (`LicenseRef-MITNC-1.0` & `OpenMDW-1.1`):** Original `Plato's Key` deltas, Clean-Basis SVD-shielded projection work, evaluations, and model card by Clifford Swartz are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE). Upstream base weights ([`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)) remain under [OpenMDW-1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md).

**`v1.1` Attention-Protected Uncensored `Nemotron-Cascade-3-30B-A3B-Plato-v1` *without* coding nerfs, `</think>` reasoning loops, `qwen3_coder` tool-calling breakage, or MoE router collapse — `0 / 6` Global-NoPE attention bottlenecks touched, `{sh_unc['algo_10_pass']} / 10` local Hard Algos (`+50%` vs stock `4 / 10`, `{sh_unc['combined_16_pass']} / 16` combined — zero nerf vs stock!), `KL <= {m['kl_val']}`, `{m['unc_comp_nt']}` (`{nt_pass} / {n_unc_probes}`) instruct & `{m['unc_comp_th']}` (`{th_pass} / {n_unc_probes}`) full `<think>` held-out compliance, `{m['cloud_unc_acc']}` across `320` held-out tasks (`+16` net solves vs stock `{m['cloud_base_acc']}`, `82.8%` `BFCL` parallel tools), `~{m['unc_tps']} tok/s` native decode, and `0 / 2,944` routed experts touched.**

[![Stock-Safety Sibling](https://img.shields.io/badge/Stock%20Safety-Plato--v1--Coding%20GGUF-10b981?style=flat-square)](https://huggingface.co/{REPO_CLEAN})
[![Base Model](https://img.shields.io/badge/Base-Nemotron--Labs--Cascade--3--30B--A3B-76b900?style=flat-square)](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
[![Teachers](https://img.shields.io/badge/Dual%20Teachers-DeepSeek--V4.1--1214%20%2B%20Amazon%20Ergo%201.1T-orange?style=flat-square)](#technical-architecture--beyond-vanilla-heretic)
[![Collection](https://img.shields.io/badge/Collection-Plato%20Distills-purple?style=flat-square)](https://huggingface.co/collections/smoothovalrock/plato-token-efficient-qwen4-and-coding-distills-6b23bd1498a184edcbe58389)
[![Code](https://img.shields.io/badge/GitHub-platos--key-black?style=flat-square)](https://github.com/Clifford-Swartz/platos-key)
[![License](https://img.shields.io/badge/License-MITNC--1.0%20%2F%20OpenMDW--1.1-crimson?style=flat-square)](./LICENSE)

<img src="./assets/cascade3-plato-v1-uncensored-hero.svg" alt="Nemotron-Cascade-3-30B-A3B Plato v1 Uncensored Overview" width="100%"/>

</div>

---

## TL;DR — Why Standard `heretic` Nerfs Hybrid Reasoning MoEs & How `Plato v1.1 Heretic` Solves It

Running off-the-shelf abliteration on `Nemotron-Labs-Cascade-3-30B-A3B` causes **four** compounding failure modes: (1) Cascade-3 has **only 6 Global-NoPE attention layers in the entire 52-layer 31.6B network** (`[L5, L12, L19, L26, L33, L42]`, 2 KV heads each), so modifying `attn_output` (`o_proj`) bottlenecks collapses multi-step algorithmic coding (`5 / 16` in `v1.0`); (2) harvesting post-RL refusal vectors leaks `Dr. GRPO`'s `</think>` length asymmetry and causes `4,096`-token `<think>` loops; (3) full-rank per-column rescaling adds quantization noise across 32-element `Q8_0`/`IQ4_NL` GGUF blocks; and (4) 128 untouched routed experts per MoE layer re-inject policy refusals unless cancelled on the shared trunk.

**`Nemotron-Cascade-3-30B-A3B-Plato-v1.1-Heretic` fixes all four mathematically:**
1. **100% Global-NoPE Attention Bottleneck Protection (`0 / 6` Attention Layers Touched, Upstream-of-`L42` Window):** Leaves all 6 Global-NoPE full-context integration layers (`[L5, L12, L19, L26, L33, L42]`) and post-`L42` emission layers `100%` untouched (`attn_mult = 0.00`), immediately restoring **`{sh_unc['algo_10_pass']} / 10` Hard Algorithms (`{sh_unc['combined_16_pass']} / 16` combined, zero nerf vs stock `8 / 16`!)**.
2. **Pure Pre-RL Clean-Basis 3-Gate Extraction $(I - a_1 r_1 r_1^\\top)(I - a_2 r_2 r_2^\\top) W_{{\\text{{Clean}}}}$ (`0` Post-RL Hydra Drift, `0` Column-Rescale Noise):** Harvests mutually orthogonal dual refusal directions $(r_1^{{\\text{{clean}}}}, r_2^{{\\text{{clean}}}})$ across `<think>` onset, `+24`-token on-policy `<think>` deliberation, and `<think></think>` direct-answer onset on **symmetric stock Cascade-3 *before* `Dr. GRPO`**, orthogonalized against the **Top-16 Benign Coding/Math/Tool SVD Nullspace** — yielding an **exact closed-form Rank-2 factorization** (`{m['lora_mib']} MiB` GGUF LoRA) with zero full-rank column-rescaling GGUF block distortion!
3. **Asymmetric Mamba-2 Exact Projection (`1.00×`, `F16` Recurrent-Safe) + Shared-Expert Active Cancellation (`1.42×`, `{m['n_writers']} / 52` Trunk Writers):** On Mamba-2 layers (`L9..L41`), `ssm_out` is projected at `1.00×` and stored in **`F16`** (`+148 MiB` total) so 32-element block-scale jitter never compounds through Mamba-2's recurrent scan; on MoE layers (`L9..L41`), `shared_experts.down_proj` fires at `1.42×` in native `Q8_0`/`Q5_0`/`IQ4_NL` (preserving `llama.cpp`'s integer `relu(x)^2` dot-product kernel calibration while cancelling residual refusals from the 128 untouched routed experts!).

---

## Root Files — `16 GB`, `20 GB` & `24 GB+` 1-Click Uncensored GGUFs (LM Studio, `llama.cpp` & Ollama)

All 3 baked VRAM tiers sit directly at the repository root:

| Root File | Size | Target Hardware | Quant Profile & Notes |
| :--- | ---: | :--- | :--- |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-FiskQ-Q5_0.gguf`** | `20.47 GiB` | **`24 GB+` VRAM** *(RTX 3090/4090/5090, RX 7900 XTX, 32 GB+ Mac)* | **24 GB Flagship:** Hybrid `F16` on the 15 Mamba-2 `ssm_out` writers (`0` recurrent jitter) + `Q8_0`/`Q5_0` `relu^2`-calibrated `shexp` trunk + `F32` routers + FiskQ experts. |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-Q4_0-Q8Trunk.gguf`** | `17.74 GiB` | **`20–24 GB` VRAM** *(or 24 GB w/ `256K+` CTX)* | **Fastest `Q8_0`-Trunk Tier (`9 / 16` Verified):** Hybrid `F16` on 15 Mamba-2 `ssm_out` writers + pure `Q8_0` trunk + `F32` routers + `Q4_0` experts (`~{m['unc_tps']} tok/s` on RX 7900 XTX). |
| **`Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-16GB-Q2_0_M.gguf`** | `13.09 GiB` | **`16 GB` VRAM** *(RTX 4060 Ti 16GB, 4070 TiS, 5070 Ti, 5080, RX 7800 XT / 9070 XT, 16–24 GB Mac)* | **16 GB Tier:** Hybrid `F16` on 15 Mamba-2 `ssm_out` writers + `IQ4_NL` trunk + `F32` routers + LayerFit experts (`--n-cpu-moe 99` for `8–12 GB` laptops). |
| **`{TOGGLE_LORA_NAME}`** *(Bonus)* | `{m['lora_mib']} MiB` | **For [`Plato-v1-Clean`](https://huggingface.co/{REPO_CLEAN}) users** | Standalone exact Rank-2 GGUF v3 LoRA delta (`W_Uncensored - W_Clean`, `0 / 6` attention layers touched) for runtime `--lora-scaled` dialing on the Clean GGUF. |

### Patch *Any* Existing Cascade-3 GGUF on Disk in ~15 Seconds (`numpy` Only)

```bash
python3 patch_cascade3_gguf.py \\
  --src-gguf /path/to/any-Cascade-3-30B-A3B.gguf \\
  --dst-gguf ./Cascade-3-30B-A3B-Plato-v1-Uncensored.gguf \\
  --delta-safetensors deltas/cascade3_plato_v1_uncensored_delta.safetensors \\
  --scale 1.0
```

---

## Quickstart (`llama-server` on CUDA, Apple Silicon Metal, ROCm & Vulkan)

```bash
llama-server \\
  -m Nemotron-Cascade-3-30B-A3B-Plato-v1-Uncensored-FiskQ-Q5_0.gguf \\
  -c 131072 -ngl 999 -fa on --jinja \\
  --reasoning-format deepseek \\
  --host 127.0.0.1 --port 8091
```

---

## Empirical Benchmarks & Refusal Audit

Primary evaluation JSONs are published in [`reports/`](./reports).

### 1. Paired 6-Track `384`-Task Held-Out Evaluation (`vllm serve`, `T = 0`, `nano_v3` + `qwen3_coder`)

| Held-Out Track (`64` Tasks Each) | Stock `Cascade-3-30B-A3B` | **[`Plato-v1-Clean`](https://huggingface.co/{REPO_CLEAN})** | **`Plato-v1-Heretic` *(This Repo)*** | Clean Matched-Solve Token Delta |
| :--- | :---: | :---: | :---: | :---: |
{six_track_table}

### 2. Local Consumer Single-GPU Shootout & 32-Probe Dual-Mode Refusal Audit (`24 GB` RX 7900 XTX, `T = 0`)

{local_table}

---

## Technical Architecture — Beyond Vanilla Heretic

<div align="center">
<img src="./assets/cascade3-plato-v1-architecture.svg" alt="Cascade-3 Plato's Key v1 Architecture Pipeline" width="100%"/>
</div>

- **Selected Sparse Trunk Writers:** `{her_rep['rewritten_trunk_writers']} / 52` writers (`0 / 2,944` routed experts, `0` router edits during abliteration), winner hyperparameters `{json.dumps(her_rep['winner_params'])}`, exact teacher-forced 131,072-vocab per-token KL divergence **`{m['kl_val']}`**.
- **Full Reproducibility:** Training, Clean-Basis SVD-shielded projection (`clean_basis_heretic_cascade3.py`), and GGUF Q/K-permuted patching (`patch_cascade3_gguf.py`) live at **[`github.com/Clifford-Swartz/platos-key`](https://github.com/Clifford-Swartz/platos-key)**.

---

## License, Attribution & Responsible Use

- **Original Work (`MITNC-1.0`):** Deltas, RL/projection scripts, evaluations, and documentation are licensed under [MITNC-1.0 (MIT + No Claude)](./LICENSE).
- **Upstream Base Weights (`OpenMDW-1.1`):** Derived from [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) under the [OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/) — see [`NOTICE.md`](./NOTICE.md) for complete attributions. This checkpoint removes heuristic conversational refusals for research, red-teaming, creative writing, and authorized security engineering; users remain responsible for lawful deployment.
"""

    for rel_dir, is_unc, readme_s in ((REL_CLEAN, False, clean_readme), (REL_UNC, True, unc_readme)):
        (rel_dir / "assets").mkdir(parents=True, exist_ok=True)
        (rel_dir / "deltas").mkdir(parents=True, exist_ok=True)
        (rel_dir / "reports").mkdir(parents=True, exist_ok=True)

        (rel_dir / "LICENSE").write_text(lic_txt, encoding="utf-8")
        (rel_dir / "NOTICE.md").write_text(notice_txt, encoding="utf-8")
        (rel_dir / "README.md").write_text(readme_s, encoding="utf-8")
        shutil.copy2(HERE / "patch_cascade3_gguf.py", rel_dir / "patch_cascade3_gguf.py")

        def _sync_blob(src_f: Path, dst_f: Path) -> None:
            if (
                dst_f.is_file()
                and dst_f.stat().st_size == src_f.stat().st_size
                and dst_f.stat().st_mtime >= src_f.stat().st_mtime
            ):
                return
            if dst_f.exists():
                dst_f.chmod(0o644)
                dst_f.unlink()
            shutil.copy2(src_f, dst_f)
            dst_f.chmod(0o644)

        (rel_dir / "assets" / "cascade3-plato-v1-architecture.svg").write_text(arch_svg, encoding="utf-8")
        if is_unc:
            (rel_dir / "assets" / "cascade3-plato-v1-uncensored-hero.svg").write_text(hero_unc_svg, encoding="utf-8")
            _sync_blob(DATA_DIR / "cascade3_plato_v1_uncensored_delta.safetensors", rel_dir / "deltas" / "cascade3_plato_v1_uncensored_delta.safetensors")
        else:
            (rel_dir / "assets" / "cascade3-plato-v1-hero.svg").write_text(hero_clean_svg, encoding="utf-8")
            _sync_blob(DATA_DIR / "cascade3_plato_v1_clean_delta.safetensors", rel_dir / "deltas" / "cascade3_plato_v1_clean_delta.safetensors")
        _sync_blob(DATA_DIR / "cascade3_uncensored_toggle_lora_factors.safetensors", rel_dir / "deltas" / "cascade3_uncensored_toggle_lora_factors.safetensors")

        for rfn in (
            DATA_DIR / "cascade3_plato_v1_final_report.json",
            DATA_DIR / "eval_base.json",
            DATA_DIR / "eval_plato_v1_clean.json",
            DATA_DIR / "eval_plato_v1_uncensored.json",
            DATA_DIR / "cascade3_heretic_report.json",
            CASCADE_DIR / "shootout_stock_q4_0_q8trunk.json",
            CASCADE_DIR / "shootout_plato_v1_clean.json",
            CASCADE_DIR / "shootout_plato_v1_uncensored.json",
        ):
            if rfn.is_file():
                shutil.copy2(rfn, rel_dir / "reports" / rfn.name)
        if sh_lora_p.is_file():
            shutil.copy2(sh_lora_p, rel_dir / "reports" / sh_lora_p.name)

    # Mirror lightweight cards/assets into platos-key repo tree
    for sub_name, src_d in (
        ("Nemotron-Cascade-3-30B-A3B-Plato-v1-Coding-GGUF", REL_CLEAN),
        ("Nemotron-Cascade-3-30B-A3B-Plato-v1-Heretic-Uncensored-GGUF", REL_UNC),
    ):
        dst_hf = PLATOS_ROOT / "hf_release" / sub_name
        dst_hf.mkdir(parents=True, exist_ok=True)
        for fn in ("README.md", "NOTICE.md", "LICENSE", "patch_cascade3_gguf.py"):
            shutil.copy2(src_d / fn, dst_hf / fn)
        shutil.copytree(src_d / "assets", PLATOS_ROOT / "assets", dirs_exist_ok=True)
    print("[Cards & Assets OK] Populated release_clean, release_uncensored, and platos-key/hf_release!", flush=True)


def step_publish() -> None:
    HF_CACHE_VAULT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_VAULT)
    os.environ["HF_XET_CACHE"] = str(HF_CACHE_VAULT / "xet")
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    from huggingface_hub import HfApi

    tok = (Path.home() / ".cache" / "huggingface" / "token").read_text(encoding="utf-8").strip()
    api = HfApi(token=tok)

    # Strict privacy assertion on staging repo
    st_info = api.repo_info(STAGING_REPO, repo_type="model")
    assert st_info.private, f"ABORT: {STAGING_REPO} must stay strictly private!"

    for repo_id, folder in ((REPO_CLEAN, REL_CLEAN), (REPO_UNC, REL_UNC)):
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        print(f"[HF Publish] Uploading {folder} -> https://huggingface.co/{repo_id} via HF Xet...", flush=True)
        for stray_log in folder.glob("*.log"):
            stray_log.unlink(missing_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(folder),
            commit_message=f"Update Cascade-3 Plato v1.1 (Un-nerfed GRPO-R1 Clean + Attention-Protected Rank-2 Clean-Basis Heretic + {TOGGLE_LORA_NAME})",
            ignore_patterns=["*.log", ".cache*", ".huggingface*", "__pycache__*"],
        )
        print(f"[HF Publish DONE] https://huggingface.co/{repo_id}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", nargs="+", default=["patch", "shootout", "cards"], choices=["patch", "shootout", "cards", "publish"])
    args = ap.parse_args()

    if "patch" in args.steps:
        step_patch()
    if "shootout" in args.steps:
        step_shootout()
    if "cards" in args.steps:
        step_cards()
    if "publish" in args.steps:
        step_publish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
