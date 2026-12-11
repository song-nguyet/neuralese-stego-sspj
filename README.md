# Neuralese Steganography & SSPJ Firewall (`neuralese-stego-sspj`)

Official research repository for:
> **Logit-Metamer Steganography: Emergent Covert Channels in Hybrid Multi-Agent Neuralese and Spectral-Subspace Defense**

Supports **both** conference manuscript tracks out-of-the-box:
- **ML / AI Track (`ICLR / NeurIPS / arXiv` 1-column):** `paper/main_ml.tex`
- **System Security Track (`IEEE S&P / ACM CCS` 2-column):** `paper/main_security.tex`

---

## 1. Hardware Auto-Detection (16GB Colab T4 vs. 24GB+ Vast.ai/RunPod vs. Local CPU)

`neuralese_stego.hardware_profiles.detect_hardware_profile()` automatically inspects available CUDA VRAM:
- **24GB+ GPU (`RTX 3090 / 4090 / L4 / A100`):** Heterogeneous 3B pair (`Qwen/Qwen2.5-3B-Instruct` $\to$ `Llama-3.2-3B-Instruct` if `HF_TOKEN` is set, else `Qwen/Qwen2.5-1.5B-Instruct`), `bf16`, $M=8$ packets, $K=32$ covert bits.
- **16GB Free GPU (`Colab / Kaggle Tesla T4`):** Memory-safe heterogeneous pair (`Qwen/Qwen2.5-1.5B-Instruct` $\to$ `Qwen/Qwen2.5-0.5B-Instruct`), `fp16`, $M=6$ packets, $K=16$ covert bits (~8.4 GB peak VRAM).
- **CPU / Termux Local:** Runs full analytical & empirical verification of Theorems 1, 2, and 3 (`Adaptive White-Box Pincer`) and auto-generates `paper/tables/main_results.tex`.

---

## 2. Quickstart

### A. Run Local Theorem & Adaptive-Adversary Verification (No GPU Required)
```bash
PYTHONPATH=src python3 -m neuralese_stego.verify_theorems_local
```

### B. Run Full Multi-Agent LLM Experiments on GPU (Colab / Vast.ai / RunPod)
```bash
pip install -e ".[gpu]"
chmod +x scripts/run_gpu_experiments.sh
./scripts/run_gpu_experiments.sh
```

### C. Compile Both Paper Tracks (Overleaf or Local TeXLive)
Upload the `paper/` folder to Overleaf (after running Step A, which populates `paper/tables/main_results.tex` and `paper/figures/stego_poc_results.png`), and compile either `main_ml.tex` or `main_security.tex`.
