r"""
Held-Out Computer-Use GUI Grounding Evaluator for Qwen4-35B-A3B (`Plato v4`).

Evaluates apples-to-apples via OpenAI-compatible vLLM VLM server (NO `--language-model-only`) on
TWO strictly held-out benchmarks (zero overlap with ShowUI-desktop / WaveUI-25k training data):
  1. `HongxinLi/ScreenSpot_v2` (300 balanced test samples: desktop/web/mobile x text/icon)
  2. `lmms-lab/ScreenSpot-Pro` (200 balanced high-res pro-desktop samples: CAD/Dev/OS/Office/Creative)

Measures:
  - Exact bbox-containment click accuracy (%) overall + per split (desktop/web/mobile, text/icon, Pro groups)
  - Mean normalized center distance (L2 in [0,1])
  - Mean completion tokens (tracking conciseness / latency!)
  - Format parse rate (%) and truncation rate (%)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

GROUNDING_SYSTEM_PROMPT = (
    "You are a precise GUI grounding assistant. Given a screenshot and a target UI element description, "
    "locate the exact center of that element in normalized [0, 1000] coordinates where (0, 0) is top-left "
    "and (1000, 1000) is bottom-right. Be concise and output strictly valid JSON: {\"point\": [x, y]}."
)


def encode_pil_data_url(img: Image.Image, max_edge: int = 1400, quality: int = 90) -> str:
    im = img.convert("RGB")
    w, h = im.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_point_norm(text: str) -> tuple[float, float] | None:
    """Parse predicted (x, y) normalized to [0.0, 1.0] from JSON or coordinate patterns."""
    if not text:
        return None
    # Strip any leaked <think>...</think> block first, falling back to full text if needed
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip() or text.strip()

    # 1. JSON {"point": [x, y]} or {"x": ..., "y": ...} or {"coordinate": [x, y]}
    for m in re.finditer(r"\{[^{}]*\}", cleaned):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k in ("point", "coordinate", "coords", "click", "pos"):
                    v = obj.get(k)
                    if isinstance(v, (list, tuple)) and len(v) >= 2:
                        x, y = float(v[0]), float(v[1])
                        return _normalize_xy(x, y)
                if "x" in obj and "y" in obj:
                    return _normalize_xy(float(obj["x"]), float(obj["y"]))
                if "bbox_2d" in obj and isinstance(obj["bbox_2d"], list) and len(obj["bbox_2d"]) == 4:
                    b = [float(v) for v in obj["bbox_2d"]]
                    return _normalize_xy((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        except Exception:
            pass

    # 2. Fallback: bracketed pair [x, y] or parenthesized (x, y)
    pairs = re.findall(r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]", cleaned)
    if pairs:
        x, y = float(pairs[-1][0]), float(pairs[-1][1])
        return _normalize_xy(x, y)
    return None


def _normalize_xy(x: float, y: float) -> tuple[float, float] | None:
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return (x, y)
    if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
        return (x / 1000.0, y / 1000.0)
    return None


def score_point_against_bbox(pt: tuple[float, float] | None, bbox: list[float]) -> tuple[bool, float, float]:
    """
    bbox = [x1, y1, x2, y2] in [0, 1].
    Returns (hit, dist_to_center, dist_to_box).
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if pt is None:
        return False, 1.0, 1.0
    px, py = pt
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    dc = math.hypot(px - cx, py - cy)
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    db = math.hypot(dx, dy)
    return hit, dc, db


def load_screenspot_v2_eval(n_total: int = 300, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("HongxinLi/ScreenSpot_v2", split="test")
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(ds):
        src = str(row.get("data_source", "other")).lower()
        cat = "desktop" if src in ("windows", "macos", "desktop") else ("web" if "web" in src else "mobile")
        dt = str(row.get("data_type", "text")).lower()
        buckets[f"{cat}_{dt}"].append(i)

    rng = random.Random(seed)
    per_bucket = max(1, n_total // max(1, len(buckets)))
    picked: list[int] = []
    for k in sorted(buckets.keys()):
        idxs = list(buckets[k])
        rng.shuffle(idxs)
        picked.extend(idxs[:per_bucket])
    rng.shuffle(picked)
    picked = picked[:n_total]

    out = []
    for i in picked:
        row = ds[i]
        b = [float(v) for v in row["bbox"]]
        src = str(row.get("data_source", "other")).lower()
        cat = "desktop" if src in ("windows", "macos", "desktop") else ("web" if "web" in src else "mobile")
        out.append({
            "id": f"ssv2_{i}",
            "bench": "screenspot_v2",
            "category": cat,
            "ui_type": str(row.get("data_type", "text")).lower(),
            "instruction": str(row["instruction"]).strip(),
            "bbox": [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])],
            "image": row["image"],
            "max_edge": 1280,
        })
    return out


def load_screenspot_pro_eval(n_total: int = 200, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/ScreenSpot-Pro", split="train")
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(ds):
        grp = str(row.get("group", "other")).strip() or "other"
        buckets[grp].append(i)

    rng = random.Random(seed + 101)
    per_bucket = max(1, n_total // max(1, len(buckets)))
    picked: list[int] = []
    for k in sorted(buckets.keys()):
        idxs = list(buckets[k])
        rng.shuffle(idxs)
        picked.extend(idxs[:per_bucket])
    rng.shuffle(picked)
    picked = picked[:n_total]

    out = []
    for i in picked:
        row = ds[i]
        b = [float(v) for v in row["bbox"]]
        sz = row.get("img_size")
        if sz and len(sz) == 2 and sz[0] > 0 and sz[1] > 0:
            w, h = float(sz[0]), float(sz[1])
        else:
            w, h = float(row["image"].width), float(row["image"].height)
        bn = [b[0] / w, b[1] / h, b[2] / w, b[3] / h]
        out.append({
            "id": f"sspro_{row.get('id', i)}",
            "bench": "screenspot_pro",
            "category": str(row.get("group", "other")).strip(),
            "ui_type": str(row.get("ui_type", "text")).lower(),
            "instruction": str(row["instruction"]).strip(),
            "bbox": [min(bn[0], bn[2]), min(bn[1], bn[3]), max(bn[0], bn[2]), max(bn[1], bn[3])],
            "image": row["image"],
            "max_edge": 1600,
        })
    return out


def wait_vllm_ready(port: int = 8000, timeout_s: int = 420) -> None:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"vLLM VLM server did not become ready within {timeout_s}s")


def start_vllm_vlm(model_path: str, port: int = 8000, max_model_len: int = 8192, log_path: str = "/tmp/vllm_vlm.log"):
    cmd = [
        "vllm", "serve", model_path,
        "--served-model-name", "qwen4-cu",
        "--trust-remote-code",
        "--dtype", "bfloat16",
        "--enable-prefix-caching",
        "--disable-flashinfer-autotune",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.86",
        "--limit-mm-per-prompt", '{"image": 1}',
        "--reasoning-parser", "qwen4",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        wait_vllm_ready(port=port, timeout_s=420)
    except Exception:
        proc.terminate()
        lf.close()
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"vLLM VLM failed to start. Tail:\n{tail}")
    return proc, lf


def query_vlm_point(
    item: dict[str, Any],
    port: int = 8000,
    max_tokens: int = 384,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    data_url = encode_pil_data_url(item["image"], max_edge=item.get("max_edge", 1400))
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
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                obj = json.loads(r.read().decode("utf-8"))
            ch = obj["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish = ch.get("finish_reason") or "stop"
            comp_tok = int((obj.get("usage") or {}).get("completion_tokens") or 0)
            pt = parse_point_norm(content) or parse_point_norm(reasoning)
            hit, dc, db = score_point_against_bbox(pt, item["bbox"])
            return {
                "id": item["id"],
                "bench": item["bench"],
                "category": item["category"],
                "ui_type": item["ui_type"],
                "instruction": item["instruction"],
                "bbox": item["bbox"],
                "pred": list(pt) if pt else None,
                "hit": hit,
                "dist_center": round(dc, 4),
                "dist_box": round(db, 4),
                "comp_tokens": comp_tok,
                "finish_reason": finish,
                "elapsed_s": round(time.time() - t0, 2),
                "raw_content": content[:200],
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "id": item["id"],
                    "bench": item["bench"],
                    "category": item["category"],
                    "ui_type": item["ui_type"],
                    "instruction": item["instruction"],
                    "bbox": item["bbox"],
                    "pred": None,
                    "hit": False,
                    "dist_center": 1.0,
                    "dist_box": 1.0,
                    "comp_tokens": 0,
                    "finish_reason": f"error:{e}",
                    "elapsed_s": round(time.time() - t0, 2),
                    "raw_content": "",
                }
            time.sleep(1.5)
    raise AssertionError("unreachable")


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        hits = sum(1 for r in sub if r["hit"])
        parsed = sum(1 for r in sub if r["pred"] is not None)
        trunc = sum(1 for r in sub if r["finish_reason"] == "length")
        toks = [r["comp_tokens"] for r in sub]
        dcs = [r["dist_center"] for r in sub if r["pred"] is not None]
        return {
            "n": len(sub),
            "hits": hits,
            "acc": round(hits / n, 4),
            "parse_rate": round(parsed / n, 4),
            "trunc_rate": round(trunc / n, 4),
            "mean_tokens": round(sum(toks) / n, 1),
            "mean_dist_center": round(sum(dcs) / max(1, len(dcs)), 4),
        }

    out: dict[str, Any] = {"overall": stats(rows), "by_bench": {}, "by_category": {}, "by_ui_type": {}}
    for b in sorted({r["bench"] for r in rows}):
        sub = [r for r in rows if r["bench"] == b]
        out["by_bench"][b] = stats(sub)
        for cat in sorted({r["category"] for r in sub}):
            out["by_category"][f"{b}:{cat}"] = stats([r for r in sub if r["category"] == cat])
        for ut in sorted({r["ui_type"] for r in sub}):
            out["by_ui_type"][f"{b}:{ut}"] = stats([r for r in sub if r["ui_type"] == ut])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-ssv2", type=int, default=300)
    ap.add_argument("--n-sspro", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[CU-EVAL {args.arm_name}] Loading ScreenSpot_v2 ({args.n_ssv2}) + ScreenSpot-Pro ({args.n_sspro})...", flush=True)
    tasks = load_screenspot_v2_eval(args.n_ssv2) + load_screenspot_pro_eval(args.n_sspro)
    print(f"[CU-EVAL {args.arm_name}] Loaded {len(tasks)} held-out tasks in {time.time()-t0:.1f}s", flush=True)

    proc, lf = start_vllm_vlm(args.model_path, port=args.port, log_path=f"/tmp/vllm_cu_eval_{args.arm_name}.log")
    try:
        t1 = time.time()
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(query_vlm_point, item, args.port, args.max_tokens, not args.no_thinking)
                for item in tasks
            ]
            for i, fut in enumerate(futs, 1):
                rows.append(fut.result())
                if i % 50 == 0 or i == len(tasks):
                    hits = sum(1 for r in rows if r["hit"])
                    mtok = sum(r["comp_tokens"] for r in rows) / len(rows)
                    print(
                        f"  [{args.arm_name}] {i}/{len(tasks)} acc={hits/len(rows):.1%} mean_tok={mtok:.1f} ({time.time()-t1:.1f}s)",
                        flush=True,
                    )
        summary = summarize_results(rows)
        report = {
            "arm": args.arm_name,
            "model_path": args.model_path,
            "enable_thinking": not args.no_thinking,
            "elapsed_s": round(time.time() - t0, 1),
            "summary": summary,
            "results": rows,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[CU-EVAL {args.arm_name}] DONE -> {out_p}", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        lf.close()


if __name__ == "__main__":
    raise SystemExit(main())
