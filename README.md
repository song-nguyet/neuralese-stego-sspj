# Logit-Metamer Steganography (STMS) & Spectral-Subspace Firewall (SSPJ)

<p align="center">
  <img src="paper/figures/stego_poc_results.png" alt="STMS & SSPJ Empirical Verification" width="100%" />
</p>

<p align="center">
  <b>Emergent Covert Channels in Hybrid Multi-Agent Neuralese and Spectral-Subspace Pincer Defense</b><br/>
  <i>Dual-Track Research Repository (ICLR / NeurIPS ML Track + IEEE S&amp;P / ACM CCS Security Track)</i><br/><br/>
  <a href="https://song-nguyet.github.io/neuralese-stego-sspj/"><b>🚀 Launch Interactive Neuralese, COCONUT BFS &amp; SAE Wiretap Lab (GitHub Pages)</b></a>
</p>

---

## Overview

Even when a pretrained LLM's vocabulary head $W_{\text{vocab}} \in \mathbb{R}^{|V| \times d}$ has full column rank ($|V| > d$, trivial algebraic null-space), its power-law singular value decay ($\sigma_1 \gg \dots \gg \sigma_d$) induces an operational **Logit-Metamer Subspace**.

- **Theorem 1 (STMS Covert Channel):** End-to-end gradient training against a white-box KL audit penalty autonomously concentrates **`98.8%` of covert payload energy** into trailing right-singular vectors $V_{r+1:d}$, transmitting `16.0 / 16.0` covert bits/packet with `99.0%` unchanged checkpoint tokens and production monitor **`ROC-AUC = 0.507` (`TPR@1%FPR = 1.1%`)**.
- **Theorem 2 (SSPJ Inline Firewall):** Chunked Gram-SVD ($W_{\text{vocab}}^\top W_{\text{vocab}} = V \Sigma^2 V^\top$ in `< 35 MB` VRAM) powers an $O(dr)$ orthogonal tail firewall $\mathcal{D}_{\gamma,\sigma}(h) = P_\parallel h + \gamma P_\perp h + \sigma P_\perp \xi$, eradicating covert capacity to **`0.00 bits`** while preserving **`97.8%` primary task utility** (outperforming `Int4` quantization and full-space Gaussian noise).
- **Theorem 3 (Complementary Subspace Pincer):** Adaptive white-box adversaries forced out of $V_\perp$ into $V_\parallel$ trigger strong logit distortion and are caught at **`ROC-AUC = 0.993` (`TPR@1%FPR = 91.5%`)**.

---

## Quickstart

```bash
git clone https://github.com/song-nguyet/neuralese-stego-sspj.git
cd neuralese-stego-sspj

# 1. Verify Theorems 1-3 & auto-generate LaTeX paper tables (CPU, ~9s)
PYTHONPATH=src python3 -m neuralese_stego.verify_theorems_local

# 2. Run Multi-Agent HuggingFace LLM Pipeline (Auto-detects 16GB Colab T4 vs 24GB+ GPU)
pip install -e ".[gpu]"
./scripts/run_gpu_experiments.sh
```

## Dual LaTeX Manuscripts
- **ML / AI Track (`ICLR / NeurIPS / arXiv`):** [`paper/main_ml.tex`](paper/main_ml.tex)
- **System Security Track (`IEEE S&P / ACM CCS`):** [`paper/main_security.tex`](paper/main_security.tex)

## License
MIT License — see [LICENSE](LICENSE).
