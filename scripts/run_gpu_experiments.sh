#!/usr/bin/env bash
set -euo pipefail

# 1-Click Runner for Colab / Kaggle (T4 16GB) and Vast.ai / RunPod (24GB+ RTX 3090/4090/L4/A100)
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"

echo "=== [Step 1/3] Running Mathematical Theorem & Adaptive Pincer Verifier ==="
python3 -m neuralese_stego.verify_theorems_local

echo "=== [Step 2/3] Running Multi-Agent LLM STMS Stealth Experiment (Auto-Detecting GPU Tier) ==="
python3 -m neuralese_stego.train_llm_pipeline \
  --steps "${STEPS:-400}" \
  --gamma 0.20 \
  --sigma-def 0.20 \
  --output-dir "$REPO_DIR/results/stms_passive"

echo "=== [Step 3/3] Running Adaptive White-Box Adversary Evaluation ==="
python3 -m neuralese_stego.train_llm_pipeline \
  --steps "${STEPS:-400}" \
  --adaptive-attacker \
  --kl-weight 4.0 \
  --gamma 0.20 \
  --sigma-def 0.20 \
  --output-dir "$REPO_DIR/results/stms_adaptive"

echo "=== All experiments finished. Results & LaTeX tables updated in results/ and paper/tables/ ==="
