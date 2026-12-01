#!/usr/bin/env bash
set -euo pipefail

# One-command Plato's Key Controlled Coding Distillation Ablation (~40 min on 1xH100 80GB, ~$2.50-$3.50)
# Override any model pair via env vars, e.g.:
#   TEACHER="google/gemma-3-27b-it" STUDENT="Qwen/Qwen3-8B" bash run_ablation.sh
#   TEACHER="nvidia/DeepSeek-V4.1-Flash-1017-NVFP4" STUDENT="thinkingmachines/Inkling-2-Mini" bash run_ablation.sh

TEACHER="${TEACHER:-Qwen/Qwen2.5-Coder-32B-Instruct}"
STUDENT="${STUDENT:-Qwen/Qwen3-8B}"
RUN_DIR="${RUN_DIR:-runs/ablation_01}"
MAX_SAMPLES="${MAX_SAMPLES:-450}"
LAMBDAS="${LAMBDAS:-0.0,0.15,0.35}"
EPOCHS="${EPOCHS:-2}"

echo "================================================================"
echo "  PLATO'S KEY CONTROLLED ABLATION"
echo "  Teacher: $TEACHER"
echo "  Student: $STUDENT"
echo "  Run Dir: $RUN_DIR | Samples: $MAX_SAMPLES | Lambdas: $LAMBDAS"
echo "================================================================"

pip install -q -r requirements.txt

echo ""
echo "[Stage 1/3] Harvesting Teacher PCA-256 line-boundary hidden states..."
python3 1_harvest_teacher.py \
  --teacher "$TEACHER" \
  --out-dir "$RUN_DIR" \
  --max-samples "$MAX_SAMPLES"

echo ""
echo "[Stage 2/3] Fitting closed-form Procrustes keys & training Arm A (SFT) vs Arm B (Plato)..."
python3 2_train_ablation.py \
  --student "$STUDENT" \
  --run-dir "$RUN_DIR" \
  --lambdas "$LAMBDAS" \
  --epochs "$EPOCHS"

echo ""
echo "[Stage 3/3] Evaluating Arm 0 (Base) vs Arm A (SFT) vs Arm B (Plato) on 164 HumanEval tasks..."
python3 3_eval_humaneval.py \
  --student "$STUDENT" \
  --run-dir "$RUN_DIR"

echo ""
echo "ALL DONE! Report saved to: $RUN_DIR/eval_report.json"
