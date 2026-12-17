r"""
Qwen4-35B-A3B `Plato v4` Computer-Use Skill Pack Trainer (1x B300, strictly 410 pure-Q8_0 trunk matrices).

Builds directly on top of verified `Plato v3 Clean` (`plato_v3_clean_delta.safetensors`) with ZERO MoE expert,
PLE, MTP, or vision-encoder changes — 100% compatible with `patch_qwen4_gguf.py` (Strata q4_lite & Unsloth GGUF)
and `diy_heretic_qwen4_v2.py`.

OS-isolated subcommands (zero VRAM leakage):
  1. `merge-v3`:     Apply `plato_v3_clean_delta.safetensors` onto `Qwen/Qwen4-35B-A3B` + copy full VLM processor.
  2. `sft`:          Stage 1 mixed multimodal SFT (ShowUI-desktop + WaveUI-25k + Set-of-Mark JAC Desktop Tooling
                     + Plato-v3 BFCL/Coding/STEM replay) strictly on the 410 pure-Q8_0 trunk matrices.
  3. `rollout`:      On-policy vLLM VLM rollouts (`G=6` per screenshot) with exact geometric bbox-containment +
                     center-proximity + conciseness reward (strictly disjoint from ScreenSpot_v2 & ScreenSpot-Pro).
  4. `update`:       Multimodal Dr. GRPO policy update (`beta_kl=0.04`, Schulman k3 KL, finite-grad skip guards)
                     strictly on the 410 pure-Q8_0 trunk matrices.
  5. `export-delta`: Stream-diff final merged model vs base `Qwen/Qwen4-35B-A3B` across the 410 pure-Q8_0 matrices.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_qwen4_cu import (  # noqa: E402
    GROUNDING_SYSTEM_PROMPT,
    encode_pil_data_url,
    parse_point_norm,
    score_point_against_bbox,
    start_vllm_vlm,
)
from qwen4_plato_common import QWEN4_HF_ID, build_surgical_module_map  # noqa: E402
from stage3_qwen4_train_plato import encode_qwen4_example  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def copy_processor_files(src_model_or_id: str, dst_dir: Path) -> None:
    """Ensure dst_dir has full tokenizer + VLM processor + custom Qwen4 *.py/jinja files for vLLM & AutoProcessor."""
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, AutoTokenizer

    dst_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = AutoProcessor.from_pretrained(src_model_or_id, trust_remote_code=True)
        proc.save_pretrained(str(dst_dir))
    except Exception as e:
        print(f"  [WARN] AutoProcessor save failed ({e}), falling back to AutoTokenizer", flush=True)
        tok = AutoTokenizer.from_pretrained(src_model_or_id, trust_remote_code=True)
        tok.save_pretrained(str(dst_dir))

    src_p = Path(src_model_or_id)
    if not src_p.is_dir():
        src_p = Path(
            snapshot_download(
                repo_id=src_model_or_id,
                allow_patterns=["*.py", "*.jinja", "*preprocessor*.json", "chat_template*", "generation_config.json"],
            )
        )
    if src_p.is_dir():
        for fp in src_p.iterdir():
            if not fp.is_file():
                continue
            if fp.suffix in (".py", ".jinja") or fp.name in (
                "preprocessor_config.json",
                "image_processor_config.json",
                "video_preprocessor_config.json",
                "chat_template.json",
                "generation_config.json",
            ):
                dst_f = dst_dir / fp.name
                if not dst_f.exists():
                    shutil.copy2(fp, dst_f)


def load_vlm_bf16(model_path: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
        model.language_model.config.use_cache = False
    return proc, model


def get_input_device(model) -> torch.device:
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_surgical_target_modules(model) -> list[str]:
    surgical_map = build_surgical_module_map(include_shared_experts=True)
    model_linear_names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    valid = []
    for full_name in sorted(surgical_map.keys()):
        if full_name in model_linear_names:
            valid.append(full_name)
        else:
            alt = full_name[len("model."):] if full_name.startswith("model.") else ("model." + full_name)
            if alt in model_linear_names:
                valid.append(alt)
    assert len(valid) == len(surgical_map), f"Matched {len(valid)}/{len(surgical_map)} surgical targets!"
    return valid


def resize_img_max(img: Image.Image, max_edge: int = 1280) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_edge:
        s = max_edge / float(max(w, h))
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
    return im


def load_cu_train_pool(
    n_showui: int,
    n_waveui: int,
    offset_showui: int = 0,
    offset_waveui: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load strictly disjoint desktop/web grounding tasks from ShowUI-desktop and WaveUI-25k."""
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    if n_showui > 0:
        ds_s = load_dataset("showlab/ShowUI-desktop", split="train")
        idxs = list(range(len(ds_s)))
        rng.shuffle(idxs)
        selected = idxs[offset_showui:]
        added = 0
        for i in selected:
            if added >= n_showui:
                break
            row = ds_s[i]
            b = row.get("bbox")
            instr = str(row.get("instruction") or "").strip()
            t = str(row.get("type") or "").lower()
            if not b or len(b) != 4 or len(instr) < 3:
                continue
            # Prefer natural descriptions over raw snake_case IDs
            if t == "original" and "_" in instr and " " not in instr and rng.random() < 0.7:
                continue
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                continue
            if (x2 - x1) < 0.004 or (y2 - y1) < 0.004:
                continue
            img = row.get("image")
            if img is None:
                continue
            items.append({
                "id": f"showui_{i}",
                "source": "showui_desktop",
                "instruction": instr,
                "bbox": [x1, y1, x2, y2],
                "image": img,
            })
            added += 1

    if n_waveui > 0:
        ds_w = load_dataset("agentsea/wave-ui-25k", split="train")
        idxs = list(range(len(ds_w)))
        rng.shuffle(idxs)
        selected = idxs[offset_waveui:]
        added = 0
        for i in selected:
            if added >= n_waveui:
                break
            row = ds_w[i]
            lang = str(row.get("language") or "English")
            if lang.lower() not in ("english", "en", ""):
                continue
            b = row.get("bbox")
            res = row.get("resolution")
            img = row.get("image")
            if not b or len(b) != 4 or img is None:
                continue
            if res and len(res) == 2 and float(res[0]) > 0 and float(res[1]) > 0:
                w, h = float(res[0]), float(res[1])
            else:
                w, h = float(img.width), float(img.height)
            x1, y1, x2, y2 = float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h
            x1, x2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
            if (x2 - x1) < 0.005 or (y2 - y1) < 0.005 or (x2 - x1) > 0.85 or (y2 - y1) > 0.85:
                continue
            # Build crisp natural instruction from WaveUI's semantic fields (NOT raw 'StaticText, link'!)
            purpose = str(row.get("purpose") or "").strip()
            name = str(row.get("name") or "").strip()
            desc = str(row.get("description") or "").strip()
            cands = [s for s in (purpose, name, desc) if len(s) >= 4 and "statictext" not in s.lower()]
            if not cands:
                continue
            instr = rng.choice(cands[:2]) if len(cands) >= 2 else cands[0]
            items.append({
                "id": f"waveui_{i}",
                "source": "waveui_25k",
                "instruction": instr[:180],
                "bbox": [x1, y1, x2, y2],
                "image": img,
            })
            added += 1

    rng.shuffle(items)
    return items


def stamp_som_example(img: Image.Image, target_bbox: list[float], target_instr: str, rng: random.Random) -> tuple[Image.Image, str, int]:
    """
    Synthesize a JAC Set-of-Mark `[1][2][3]` training image + UIA element table around a real UI target
    plus realistic non-overlapping distractor boxes, returning (annotated_img, element_table_text, target_elem_id).
    """
    im = resize_img_max(img, 1280).copy()
    w, h = im.size
    draw = ImageDraw.Draw(im)

    tx1, ty1, tx2, ty2 = [
        int(round(target_bbox[0] * w)),
        int(round(target_bbox[1] * h)),
        int(round(target_bbox[2] * w)),
        int(round(target_bbox[3] * h)),
    ]
    roles = ["Button", "Link", "Tab", "MenuItem", "Edit", "CheckBox", "ListItem"]
    distractor_names = [
        "File", "Edit", "View", "Settings", "Search", "Cancel", "Close", "Refresh",
        "Back", "Next", "Help", "Profile", "Export", "Save", "Open", "Filter",
    ]

    boxes = [("target", tx1, ty1, tx2, ty2, rng.choice(roles), target_instr[:48])]
    n_dist = rng.randint(5, 11)
    for _ in range(n_dist * 4):
        if len(boxes) >= n_dist + 1:
            break
        bw = rng.randint(max(24, w // 25), max(48, w // 8))
        bh = rng.randint(max(18, h // 32), max(32, h // 12))
        bx1 = rng.randint(8, max(9, w - bw - 8))
        by1 = rng.randint(8, max(9, h - bh - 8))
        bx2, by2 = bx1 + bw, by1 + bh
        # Non-overlapping with existing boxes
        overlap = False
        for _, ox1, oy1, ox2, oy2, _, _ in boxes:
            if not (bx2 + 6 < ox1 or bx1 > ox2 + 6 or by2 + 6 < oy1 or by1 > oy2 + 6):
                overlap = True
                break
        if not overlap:
            boxes.append(("dist", bx1, by1, bx2, by2, rng.choice(roles), rng.choice(distractor_names)))

    rng.shuffle(boxes)
    target_id = 1
    lines = [
        f"Desktop observed ({w}x{h}, 18ms). Set-of-Mark badges [1..{len(boxes)}] stamped on image.",
        "Interactive elements (prefer `elem_id` in jac__desktop_act):",
    ]
    for idx, (kind, x1, y1, x2, y2, role, name) in enumerate(boxes, 1):
        if kind == "target":
            target_id = idx
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        draw.rectangle([x1, y1, x2, y2], outline=(255, 200, 0), width=2)
        badge_w = 10 + 7 * len(str(idx))
        badge_h = 16
        bx = max(0, min(w - badge_w, x1))
        by = max(0, min(h - badge_h, y1))
        draw.rectangle([bx, by, bx + badge_w, by + badge_h], fill=(250, 204, 21))
        draw.text((bx + 4, by + 2), str(idx), fill=(15, 18, 24))
        lines.append(f'  [{idx}] {role} "{name}" center=({cx},{cy}) box=({x1},{y1},{x2-x1}x{y2-y1})')

    return im, "\n".join(lines), target_id


# ---------------------------------------------------------------------------
# Subcommand 1: merge-v3
# ---------------------------------------------------------------------------
def cmd_merge_v3(args: argparse.Namespace) -> int:
    from diy_heretic_qwen4_v2 import apply_delta_safetensors_inplace

    t0 = time.time()
    print(f"[MERGE-V3] Loading base {args.base_model} + delta {args.v3_delta}...", flush=True)
    proc, model = load_vlm_bf16(args.base_model)
    apply_delta_safetensors_inplace(model, Path(args.v3_delta))

    out_p = Path(args.out_model)
    out_p.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_p))
    proc.save_pretrained(str(out_p))
    copy_processor_files(args.base_model, out_p)
    print(f"[MERGE-V3] Merged & saved -> {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Multimodal Tokenization Helper (Exact prompt-masked labels for Qwen4 VLM)
# ---------------------------------------------------------------------------
def build_vlm_inputs_and_prompt_len(
    proc,
    messages_prompt: list[dict],
    messages_full: list[dict],
    images: list[Image.Image] | None,
) -> tuple[dict[str, torch.Tensor], int]:
    prompt_str = proc.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
    full_str = proc.apply_chat_template(messages_full, tokenize=False, add_generation_prompt=False)
    if images:
        p_in = proc(text=[prompt_str], images=images, return_tensors="pt")
        f_in = proc(text=[full_str], images=images, return_tensors="pt")
    else:
        p_in = proc(text=[prompt_str], return_tensors="pt")
        f_in = proc(text=[full_str], return_tensors="pt")
    p_ids = p_in["input_ids"][0].tolist()
    f_ids = f_in["input_ids"][0].tolist()
    pref = 0
    for a, b in zip(p_ids, f_ids):
        if a != b:
            break
        pref += 1
    prompt_len = pref if pref >= max(8, len(p_ids) - 4) else len(p_ids)
    return dict(f_in), prompt_len


# ---------------------------------------------------------------------------
# Subcommand 2: sft (Stage 1 Concise Grounding + SoM + Plato-v3 Replay)
# ---------------------------------------------------------------------------
def cmd_sft(args: argparse.Namespace) -> int:
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    set_seed(args.seed)
    rng = random.Random(args.seed)

    print(f"[SFT] Loading CU dataset (ShowUI={args.n_showui}, WaveUI={args.n_waveui}, SoM={args.n_som})...", flush=True)
    raw_cu = load_cu_train_pool(args.n_showui + args.n_som, args.n_waveui, offset_showui=0, offset_waveui=0, seed=args.seed)
    som_pool = raw_cu[: args.n_som]
    ground_pool = raw_cu[args.n_som:]

    # Build unified training examples: (messages_prompt, messages_full, images_or_None)
    examples: list[tuple[list[dict], list[dict], list[Image.Image] | None]] = []

    for item in ground_pool:
        img = resize_img_max(item["image"], 1280)
        x1, y1, x2, y2 = item["bbox"]
        cx = int(round(((x1 + x2) / 2.0) * 1000.0))
        cy = int(round(((y1 + y2) / 2.0) * 1000.0))
        cx = max(0, min(1000, cx))
        cy = max(0, min(1000, cy))
        m_prompt = [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": f"Locate and click this UI element: {item['instruction']}\nRespond with JSON: {{\"point\": [x, y]}}",
                    },
                ],
            },
        ]
        target_json = json.dumps({"point": [cx, cy]})
        m_full = m_prompt + [
            {
                "role": "assistant",
                "reasoning_content": f"The target '{item['instruction'][:60]}' is centered near ({cx}, {cy}).",
                "content": target_json,
            }
        ]
        examples.append((m_prompt, m_full, [img]))

    som_sys = (
        "You are JAC, a native Windows desktop agent. Given a Set-of-Mark screenshot and UIA element table, "
        "choose the exact `jac__desktop_act` JSON action using `elem_id` when present (or fallback `x,y`). Be concise."
    )
    for item in som_pool:
        im_som, table_txt, tid = stamp_som_example(item["image"], item["bbox"], item["instruction"], rng)
        m_prompt = [
            {"role": "system", "content": som_sys},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": f"Goal: click the element to {item['instruction']}.\n\n{table_txt}\n\nReturn the exact tool call JSON for jac__desktop_act.",
                    },
                ],
            },
        ]
        act_json = json.dumps({"tool": "jac__desktop_act", "arguments": {"action": "click", "elem_id": tid}})
        m_full = m_prompt + [
            {
                "role": "assistant",
                "reasoning_content": f"Badge [{tid}] matches '{item['instruction'][:50]}'. Click elem_id {tid}.",
                "content": act_json,
            }
        ]
        examples.append((m_prompt, m_full, [im_som]))

    # Add Plato-v3 text/tool/coding replay to guarantee zero catastrophic forgetting!
    # Examples are unified dicts: {"kind": "vlm", ...} or {"kind": "replay", "row": r}
    unified: list[dict[str, Any]] = [
        {"kind": "vlm", "m_prompt": mp, "m_full": mf, "images": imgs}
        for (mp, mf, imgs) in examples
    ]
    replay_added = 0
    if args.replay_jsonl and Path(args.replay_jsonl).is_file() and args.n_replay > 0:
        replay_rows = [json.loads(ln) for ln in Path(args.replay_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Stratified sample across tracks (especially BFCL + coding + STEM)
        by_tr: dict[str, list[dict]] = {}
        for r in replay_rows:
            if isinstance(r.get("messages"), list) and r.get("completion_text"):
                by_tr.setdefault(str(r.get("track", "other")), []).append(r)
        per_tr = max(1, args.n_replay // max(1, len(by_tr)))
        picked_rep: list[dict] = []
        for tr in sorted(by_tr.keys()):
            pool_t = list(by_tr[tr])
            rng.shuffle(pool_t)
            picked_rep.extend(pool_t[:per_tr])
        rng.shuffle(picked_rep)
        for r in picked_rep[: args.n_replay]:
            unified.append({"kind": "replay", "row": r})
            replay_added += 1
    rng.shuffle(unified)
    print(f"[SFT] Total examples={len(unified)} (ground={len(ground_pool)}, som={len(som_pool)}, replay={replay_added})", flush=True)

    proc, model = load_vlm_bf16(args.model_path)
    tok = getattr(proc, "tokenizer", proc)
    for p in model.parameters():
        p.requires_grad = False
    valid_targets = get_surgical_target_modules(model)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", target_modules=valid_targets)
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    in_dev = get_input_device(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(unified) / args.grad_accum))
    warmup_steps = max(2, total_steps // 12)

    def lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = (st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model.train()
    opt.zero_grad()

    loss_sum, n_used, step, skip_nan, skip_len, accum = 0.0, 0, 0, 0, 0, 0
    for i, uex in enumerate(unified):
        try:
            if uex["kind"] == "vlm":
                batch, p_len = build_vlm_inputs_and_prompt_len(proc, uex["m_prompt"], uex["m_full"], uex["images"])
            else:
                f_ids, p_len = encode_qwen4_example(tok, uex["row"], args.max_seq_len)
                batch = {
                    "input_ids": torch.tensor([f_ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(f_ids)), dtype=torch.long),
                }
        except Exception as e:
            skip_len += 1
            if skip_len <= 5:
                print(f"  [WARN SFT] tokenize skip ex={i}: {e}", flush=True)
            continue

        seq_len = int(batch["input_ids"].shape[1])
        if seq_len > args.max_seq_len or p_len >= seq_len - 1:
            skip_len += 1
            continue

        batch = {k: v.to(in_dev) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[:, :p_len] = -100

        out = model(**batch, labels=labels)
        loss = out.loss / float(args.grad_accum)
        if not torch.isfinite(loss):
            skip_nan += 1
            continue
        loss.backward()
        loss_sum += float(loss.detach().item() * args.grad_accum)
        n_used += 1
        accum += 1

        if accum >= args.grad_accum or (i + 1) == len(unified):
            gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                sched.step()
                step += 1
            else:
                skip_nan += 1
                print(f"  [WARN SFT] Skipped non-finite grad_norm={gn} at ex={i+1}", flush=True)
            opt.zero_grad()
            accum = 0
            if step > 0 and (step % 15 == 0 or (i + 1) == len(unified)):
                print(
                    f"  [SFT] step={step}/{total_steps} ex={i+1}/{len(unified)} "
                    f"ce={loss_sum/max(1,n_used):.4f} lr={sched.get_last_lr()[0]:.2e} skip_nan={skip_nan} skip_len={skip_len}",
                    flush=True,
                )

    # Gate B: verify finiteness before merge
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"SFT Gate B FAIL: non-finite param {n}!"

    merged = model.merge_and_unload()
    out_p = Path(args.out_model)
    out_p.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_p))
    proc.save_pretrained(str(out_p))
    copy_processor_files(args.model_path, out_p)
    print(f"[SFT] Merged & saved -> {out_p} in {time.time()-t0:.1f}s (used={n_used}, skip_nan={skip_nan})", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: rollout (On-Policy VLM Rollouts with Exact BBox Reward)
# ---------------------------------------------------------------------------
def compute_grounding_reward(
    content: str,
    reasoning: str,
    finish_reason: str,
    comp_tokens: int,
    bbox: list[float],
) -> tuple[float, bool, tuple[float, float] | None]:
    if finish_reason == "length":
        return -0.50, False, None
    pt = parse_point_norm(content) or parse_point_norm(reasoning)
    if pt is None:
        return -0.25, False, None
    hit, dc, db = score_point_against_bbox(pt, bbox)
    x1, y1, x2, y2 = bbox
    half_diag = max(1e-4, 0.5 * math.hypot(x2 - x1, y2 - y1))
    if hit:
        center_bonus = 0.25 * max(0.0, 1.0 - dc / half_diag)
        if comp_tokens <= 80:
            conc_bonus = 0.20
        elif comp_tokens <= 180:
            conc_bonus = 0.20 * (1.0 - (comp_tokens - 80) / 100.0)
        else:
            conc_bonus = -0.15 * min(1.0, (comp_tokens - 180) / 180.0)
        return 1.0 + center_bonus + conc_bonus, True, pt
    # Smooth near-miss shaping so hard small icons still produce clean relative advantages
    near = 0.18 * math.exp(-db / 0.08)
    return near, False, pt


def _query_vlm_multi(item: dict[str, Any], img_path: str, n: int, temperature: float, port: int) -> list[dict[str, Any]]:
    data_url = encode_pil_data_url(item["image"], max_edge=1280)
    payload = {
        "model": "qwen4-cu",
        "messages": [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": f"Locate and click this UI element: {item['instruction']}\nRespond with JSON: {{\"point\": [x, y]}}",
                    },
                ],
            },
        ],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": 320,
        "n": n,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                obj = json.loads(r.read().decode("utf-8"))
            out = []
            for ch in obj.get("choices", []):
                msg = ch.get("message") or {}
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                content = msg.get("content") or ""
                finish = ch.get("finish_reason") or "stop"
                est_tok = max(1, (len(reasoning) + len(content)) // 4)
                out.append({
                    "reasoning": reasoning,
                    "content": content,
                    "finish_reason": finish,
                    "est_tokens": est_tok,
                })
            return out
        except Exception as e:
            if attempt == 2:
                print(f"  [WARN rollout] failed {item['id']}: {e}", flush=True)
                return []
            time.sleep(1.5)
    return []


def cmd_rollout(args: argparse.Namespace) -> int:
    t0 = time.time()
    set_seed(args.seed + args.round * 131)
    img_dir = Path(args.out_jsonl).parent / f"rollout_imgs_r{args.round}"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint offset from SFT (which used [0..n_showui+n_som] and [0..n_waveui])
    off_s = 1200 + (args.round - 1) * args.n_showui
    off_w = 1200 + (args.round - 1) * args.n_waveui
    tasks = load_cu_train_pool(args.n_showui, args.n_waveui, offset_showui=off_s, offset_waveui=off_w, seed=args.seed)
    print(f"[ROLLOUT r{args.round}] Loaded {len(tasks)} disjoint grounding prompts (G={args.group_size})", flush=True)

    img_paths: dict[str, str] = {}
    for item in tasks:
        im = resize_img_max(item["image"], 1280)
        p = img_dir / f"{item['id']}.jpg"
        im.save(p, format="JPEG", quality=90)
        img_paths[item["id"]] = str(p)

    proc, lf = start_vllm_vlm(args.model_path, port=args.port, log_path=f"/tmp/vllm_cu_rollout_r{args.round}.log")
    try:
        rows_out = []
        n_hit, n_tot, n_active_groups = 0, 0, 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                (item, ex.submit(_query_vlm_multi, item, img_paths[item["id"]], args.group_size, args.temperature, args.port))
                for item in tasks
            ]
            for idx, (item, fut) in enumerate(futs, 1):
                choices = fut.result()
                if len(choices) < 2:
                    continue
                scored = []
                for c in choices:
                    rew, hit, pt = compute_grounding_reward(
                        c["content"], c["reasoning"], c["finish_reason"], c["est_tokens"], item["bbox"]
                    )
                    scored.append((c, rew, hit, pt))
                    n_tot += 1
                    if hit:
                        n_hit += 1
                rews = [x[1] for x in scored]
                mean_r = sum(rews) / len(rews)
                if max(rews) - min(rews) < 0.05:
                    continue
                n_active_groups += 1
                for c, rew, hit, pt in scored:
                    adv = rew - mean_r
                    if abs(adv) < 1e-3:
                        continue
                    rows_out.append({
                        "id": item["id"],
                        "source": item["source"],
                        "instruction": item["instruction"],
                        "bbox": item["bbox"],
                        "image_path": img_paths[item["id"]],
                        "reasoning": c["reasoning"],
                        "content": c["content"],
                        "finish_reason": c["finish_reason"],
                        "reward": round(rew, 4),
                        "advantage": round(adv, 4),
                        "hit": hit,
                    })
                if idx % 40 == 0 or idx == len(tasks):
                    print(
                        f"  [ROLLOUT r{args.round}] {idx}/{len(tasks)} hit={n_hit/max(1,n_tot):.1%} "
                        f"active_groups={n_active_groups} rows={len(rows_out)} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        out_p = Path(args.out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows_out:
                f.write(json.dumps(r) + "\n")
        print(f"[ROLLOUT r{args.round}] Saved {len(rows_out)} non-zero-adv rows -> {out_p}", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        lf.close()


# ---------------------------------------------------------------------------
# Subcommand 4: update (Multimodal Dr. GRPO Policy Update)
# ---------------------------------------------------------------------------
def _vlm_comp_logprobs(model, batch: dict[str, torch.Tensor], prompt_len: int) -> torch.Tensor:
    out = model(**batch)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    targets = batch["input_ids"][:, prompt_len:]
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0)


def cmd_update(args: argparse.Namespace) -> int:
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    set_seed(args.seed + args.round * 313)
    rng = random.Random(args.seed + args.round * 313)

    raw_rows = [json.loads(ln) for ln in Path(args.rollout_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(raw_rows)
    rows = raw_rows[: args.max_samples]
    print(f"[GRPO-CU r{args.round}] Loaded {len(rows)}/{len(raw_rows)} rollout samples", flush=True)
    if not rows:
        print("[GRPO-CU] No active samples; copying model unchanged.", flush=True)
        shutil.copytree(args.model_path, args.out_model, dirs_exist_ok=True)
        return 0

    # Prepare tokenized multimodal batches (CPU)
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    prepared: list[tuple[dict[str, torch.Tensor], int, float]] = []
    for r in rows:
        try:
            img = Image.open(r["image_path"]).convert("RGB")
            m_prompt = [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": f"Locate and click this UI element: {r['instruction']}\nRespond with JSON: {{\"point\": [x, y]}}",
                        },
                    ],
                },
            ]
            asst: dict[str, Any] = {"role": "assistant", "content": r["content"]}
            if r.get("reasoning"):
                asst["reasoning_content"] = r["reasoning"]
            m_full = m_prompt + [asst]
            batch, p_len = build_vlm_inputs_and_prompt_len(proc, m_prompt, m_full, [img])
            seq_len = int(batch["input_ids"].shape[1])
            if seq_len <= args.max_seq_len and p_len < seq_len - 1:
                prepared.append((batch, p_len, float(r["advantage"])))
        except Exception:
            continue
    print(f"[GRPO-CU r{args.round}] Prepared {len(prepared)} valid multimodal sequences", flush=True)

    # 1. Reference log-probs on Stage 1 SFT anchor model
    print(f"[GRPO-CU r{args.round}] Computing reference log-probs from {args.ref_path}...", flush=True)
    _, ref_model = load_vlm_bf16(args.ref_path)
    ref_model.eval()
    ref_dev = get_input_device(ref_model)
    ref_lps: list[torch.Tensor] = []
    with torch.no_grad():
        for batch, p_len, _ in prepared:
            b_dev = {k: v.to(ref_dev) for k, v in batch.items()}
            ref_lps.append(_vlm_comp_logprobs(ref_model, b_dev, p_len).half().cpu())
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Policy update strictly on the 410 pure-Q8_0 trunk matrices
    print(f"[GRPO-CU r{args.round}] Loading policy {args.model_path}...", flush=True)
    proc, model = load_vlm_bf16(args.model_path)
    for p in model.parameters():
        p.requires_grad = False
    valid_targets = get_surgical_target_modules(model)
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", target_modules=valid_targets)
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    in_dev = get_input_device(model)
    old_lps: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for batch, p_len, _ in prepared:
            b_dev = {k: v.to(in_dev) for k, v in batch.items()}
            old_lps.append(_vlm_comp_logprobs(model, b_dev, p_len).half().cpu())

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    model.train()
    opt.zero_grad()

    loss_sum, kl_sum, n_used, step, skip_nan, accum = 0.0, 0.0, 0, 0, 0, 0
    clip_eps = 0.20
    for i, ((batch, p_len, adv), old_lp_c, ref_lp_c) in enumerate(zip(prepared, old_lps, ref_lps)):
        b_dev = {k: v.to(in_dev) for k, v in batch.items()}
        cur_lp = _vlm_comp_logprobs(model, b_dev, p_len)
        old_lp = old_lp_c.to(cur_lp.device, dtype=torch.float32)
        ref_lp = ref_lp_c.to(cur_lp.device, dtype=torch.float32)

        log_ratio = torch.clamp(cur_lp - old_lp, -10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=cur_lp.device)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pg_loss = -torch.minimum(surr1, surr2)

        kl_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

        # Dr. GRPO fixed constant normalizer (256 tokens for concise CU completions)
        loss = (pg_loss + args.beta_kl * kl_tok).sum() / (256.0 * args.grad_accum)
        if not torch.isfinite(loss):
            skip_nan += 1
            continue
        loss.backward()
        loss_sum += float(loss.detach().item() * args.grad_accum)
        kl_sum += float(kl_tok.detach().mean().item())
        n_used += 1
        accum += 1

        if accum >= args.grad_accum or (i + 1) == len(prepared):
            gn = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
            if torch.isfinite(gn):
                opt.step()
                step += 1
            else:
                skip_nan += 1
                print(f"  [WARN GRPO-CU r{args.round}] Skipped non-finite grad_norm={gn} at ex={i+1}", flush=True)
            opt.zero_grad()
            accum = 0
            if step > 0 and (step % 10 == 0 or (i + 1) == len(prepared)):
                print(
                    f"  [GRPO-CU r{args.round}] step={step} ex={i+1}/{len(prepared)} "
                    f"loss={loss_sum/max(1,n_used):.4f} kl={kl_sum/max(1,n_used):.4f} skip_nan={skip_nan}",
                    flush=True,
                )

    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p).all(), f"GRPO-CU Gate B FAIL: non-finite param {n}!"

    merged = model.merge_and_unload()
    out_p = Path(args.out_model)
    out_p.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_p))
    proc.save_pretrained(str(out_p))
    copy_processor_files(args.model_path, out_p)
    print(
        f"[GRPO-CU r{args.round}] Merged & saved -> {out_p} in {time.time()-t0:.1f}s "
        f"(mean_kl={kl_sum/max(1,n_used):.4f}, skip_nan={skip_nan})",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 5: export-delta (Shard-streaming exact diff vs base Qwen4)
# ---------------------------------------------------------------------------
def _resolve_hf_dir(model_or_id: str) -> Path:
    p = Path(model_or_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_or_id, local_files_only=False))


def _load_weight_map(model_dir: Path) -> dict[str, Path]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wm.items()}
    single = model_dir / "model.safetensors"
    assert single.is_file(), f"No safetensors index or file in {model_dir}"
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def cmd_export_delta(args: argparse.Namespace) -> int:
    t0 = time.time()
    base_dir = _resolve_hf_dir(args.base_model)
    tuned_dir = _resolve_hf_dir(args.tuned_model)
    base_wm = _load_weight_map(base_dir)
    tuned_wm = _load_weight_map(tuned_dir)

    surgical_map = build_surgical_module_map(include_shared_experts=True)
    # Group needed keys by tuned shard to minimize peak RAM
    delta_out: dict[str, torch.Tensor] = {}
    max_rel = 0.0
    rel_norms = []

    for full_mod, gg_name in sorted(surgical_map.items()):
        k_weight = full_mod + ".weight"
        tb_k = k_weight if k_weight in base_wm else (k_weight[len("model."):] if k_weight.startswith("model.") else "model." + k_weight)
        tt_k = k_weight if k_weight in tuned_wm else (k_weight[len("model."):] if k_weight.startswith("model.") else "model." + k_weight)
        with safe_open(str(base_wm[tb_k]), framework="pt", device="cpu") as fb:
            wb = fb.get_tensor(tb_k).float()
        with safe_open(str(tuned_wm[tt_k]), framework="pt", device="cpu") as ft:
            wt = ft.get_tensor(tt_k).float()
        dv = wt - wb
        assert torch.isfinite(dv).all(), f"Non-finite delta in {gg_name}!"
        rn = float(torch.linalg.norm(dv) / (torch.linalg.norm(wb) + 1e-8))
        rel_norms.append(rn)
        max_rel = max(max_rel, rn)
        delta_out[gg_name] = dv.to(torch.bfloat16)

    out_p = Path(args.out_delta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(delta_out, str(out_p))
    print(
        f"[EXPORT-DELTA] Wrote {len(delta_out)} surgical tensors -> {out_p} "
        f"({out_p.stat().st_size / (1024**3):.2f} GiB, max_rel={max_rel:.2%}, mean_rel={sum(rel_norms)/len(rel_norms):.2%}) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("merge-v3")
    p_m.add_argument("--base-model", default=QWEN4_HF_ID)
    p_m.add_argument("--v3-delta", required=True)
    p_m.add_argument("--out-model", required=True)

    p_s = sub.add_parser("sft")
    p_s.add_argument("--model-path", required=True)
    p_s.add_argument("--out-model", required=True)
    p_s.add_argument("--replay-jsonl", default="")
    p_s.add_argument("--n-showui", type=int, default=650)
    p_s.add_argument("--n-waveui", type=int, default=550)
    p_s.add_argument("--n-som", type=int, default=200)
    p_s.add_argument("--n-replay", type=int, default=250)
    p_s.add_argument("--lora-r", type=int, default=64)
    p_s.add_argument("--lora-alpha", type=int, default=64)
    p_s.add_argument("--lr", type=float, default=1.2e-5)
    p_s.add_argument("--grad-accum", type=int, default=8)
    p_s.add_argument("--max-seq-len", type=int, default=4096)
    p_s.add_argument("--seed", type=int, default=42)

    p_r = sub.add_parser("rollout")
    p_r.add_argument("--model-path", required=True)
    p_r.add_argument("--out-jsonl", required=True)
    p_r.add_argument("--round", type=int, default=1)
    p_r.add_argument("--n-showui", type=int, default=130)
    p_r.add_argument("--n-waveui", type=int, default=130)
    p_r.add_argument("--group-size", type=int, default=6)
    p_r.add_argument("--temperature", type=float, default=0.75)
    p_r.add_argument("--workers", type=int, default=16)
    p_r.add_argument("--port", type=int, default=8000)
    p_r.add_argument("--seed", type=int, default=42)

    p_u = sub.add_parser("update")
    p_u.add_argument("--model-path", required=True)
    p_u.add_argument("--ref-path", required=True)
    p_u.add_argument("--rollout-jsonl", required=True)
    p_u.add_argument("--out-model", required=True)
    p_u.add_argument("--round", type=int, default=1)
    p_u.add_argument("--lora-r", type=int, default=64)
    p_u.add_argument("--lora-alpha", type=int, default=64)
    p_u.add_argument("--lr", type=float, default=1.0e-5)
    p_u.add_argument("--beta-kl", type=float, default=0.04)
    p_u.add_argument("--grad-accum", type=int, default=8)
    p_u.add_argument("--max-samples", type=int, default=480)
    p_u.add_argument("--max-seq-len", type=int, default=4096)
    p_u.add_argument("--seed", type=int, default=42)

    p_e = sub.add_parser("export-delta")
    p_e.add_argument("--base-model", default=QWEN4_HF_ID)
    p_e.add_argument("--tuned-model", required=True)
    p_e.add_argument("--out-delta", required=True)

    args = ap.parse_args()
    dispatch = {
        "merge-v3": cmd_merge_v3,
        "sft": cmd_sft,
        "rollout": cmd_rollout,
        "update": cmd_update,
        "export-delta": cmd_export_delta,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
