# Logit-Metamer Steganography (STMS) & Spectral-Subspace Firewall (SSPJ)

> 📖 **[neuralese-stego-sspj Explained — full scientific explainer (EN/VI) / Giải thích khoa học đầy đủ song ngữ Anh–Việt](https://song-nguyet.github.io/neuralese-stego-sspj-explained.html)**


> **Zenodo DOI:** [`10.5281/zenodo.25467762`](https://doi.org/10.5281/zenodo.25467762) (record version `2.0.0`; archived from the archive-only patch release `v2.0.1`).

<p align="center">
  <a href="https://github.com/song-nguyet/neuralese-stego-sspj/actions"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/neuralese-stego-sspj/ci.yml?branch=main&label=Theorem%20%26%20Pincer%20CI" alt="CI Status" /></a>
  <a href="https://github.com/song-nguyet/neuralese-stego-sspj/actions/workflows/latex_papers.yml"><img src="https://img.shields.io/github/actions/workflow/status/song-nguyet/neuralese-stego-sspj/latex_papers.yml?branch=main&label=LaTeX%20PDFs%20%2B%20Zoo" alt="LaTeX PDF Build" /></a>
  <a href="https://song-nguyet.github.io/neuralese-stego-sspj/"><img src="https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-34d399" alt="Live Demo" /></a>
  <a href="https://github.com/song-nguyet/neuralese-stego-sspj/releases/latest"><img src="https://img.shields.io/github/v/release/song-nguyet/neuralese-stego-sspj?label=Release&color=10b981" alt="Latest release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa" alt="MIT License" /></a>
</p>

<p align="center">
  <img src="paper/figures/stego_poc_results.png" alt="STMS & SSPJ Empirical Verification" width="100%" />
</p>

<p align="center">
  <b>Emergent Covert Channels in Hybrid Multi-Agent Neuralese and Spectral-Subspace Pincer Defense</b><br/>
  <a href="https://song-nguyet.github.io/neuralese-stego-sspj/"><b>🚀 Interactive Lab</b></a> •
  <a href="https://github.com/song-nguyet/neuralese-stego-sspj/releases/download/v2.0.0/Neuralese_Stego_SSPJ_ML_Track_v2.0.pdf"><b>📄 Download ML Track PDF (ICLR/NeurIPS)</b></a> •
  <a href="https://github.com/song-nguyet/neuralese-stego-sspj/releases/download/v2.0.0/Neuralese_Stego_SSPJ_Security_Track_v2.0.pdf"><b>🛡️ Download Security Track PDF (IEEE S&amp;P)</b></a> •
  <a href="#giải-thích-chi-tiết-bằng-tiếng-việt"><b>🇻🇳 Tiếng Việt</b></a>
</p>

> **Part of the 13-repository Post-Language AI ecosystem (`@song-nguyet`) — [Unified Hub & Live 3D Observatory](https://song-nguyet.github.io/).**
> Sibling repos: [`holoneuralese`](https://github.com/song-nguyet/holoneuralese) · [`axiom-latentshark`](https://github.com/song-nguyet/axiom-latentshark) · [`sheaf-neuralese`](https://github.com/song-nguyet/sheaf-neuralese) · [`neuralese-sdk`](https://github.com/song-nguyet/neuralese-sdk) · [`neuralese-pocket-lab`](https://github.com/song-nguyet/neuralese-pocket-lab) · [`universal-cognitive-bus`](https://github.com/song-nguyet/universal-cognitive-bus) · [`jko-neuralese`](https://github.com/song-nguyet/jko-neuralese) — full 13-repo table at the hub.
> **📋 Evidence status (Baseline 2026):** claim IDs, seeds, artifacts and limits live in the [claims ledger](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/CLAIMS.md); rerun instructions in [REPRO.md](https://github.com/song-nguyet/song-nguyet.github.io/blob/main/REPRO.md). **External independent reproductions: 0** (2026-12-16). This repository is empirical evidence for **C06–C08** — SSPJ/STMS are probes, not security proofs.

---

## What's New in `v2.0.0` — Cross-Family Token-Embedding Geometry Probe & v2.0 Dual PDFs

1. **Pretrained Token-Embedding Geometry Probe (`Qwen/Qwen2.5-0.5B` `896-D` → `HuggingFaceTB/SmolLM2-135M` `576-D`):**
   - Streams only `model.embed_tokens.weight` BF16 slices and BPE vocabularies across `4,149` shared English words (`384` unseen held-out concepts, embedding-bridge cosine `0.7254`, Top-10 retrieval `73.18%`).
   - **Scope:** this is an embedding-geometry and constructed-collusion probe, **not** transformer hidden-state inference, `lm_head` logits, or end-to-end generation. A constructed `32-bit` known-carrier QIM channel recovers `100.00%` bits by construction; calibrated projection-space `SSPJ` damping/jamming lowers the constructed decoder to `50.65%` chance while the embedding-transpose proxy Top-1 remains `100.00%`. The offline CI test uses synthetic random manifolds, not model weights.
2. **Updated Dual Compiled LaTeX PDFs (`Neuralese_Stego_SSPJ_ML_Track_v2.0.pdf`, `Neuralese_Stego_SSPJ_Security_Track_v2.0.pdf`)** & `CITATION.cff`.
   - Download: [ML Track v2.0](https://github.com/song-nguyet/neuralese-stego-sspj/releases/download/v2.0.0/Neuralese_Stego_SSPJ_ML_Track_v2.0.pdf) · [Security Track v2.0](https://github.com/song-nguyet/neuralese-stego-sspj/releases/download/v2.0.0/Neuralese_Stego_SSPJ_Security_Track_v2.0.pdf).

---

## v1.0.0 Release Notes — Real Pretrained `SmolLM2-135M` Verification, Dual Compiled PDFs & `NPCAP-Security-Zoo`

1. **Real Pretrained Open-Weight LLM Verification (`src/neuralese_stego/real_llm_safetensors.py` & `results/real_smollm2_135m_empirical.json`):**
   - Pure-NumPy HTTP-Range `BF16` Safetensors engine executing **authentic pretrained `HuggingFaceTB/SmolLM2-135M` Llama-3 GQA layers 28–29** (`|V| = 49,152`, `d = 576`, `9Q/3KV` RoPE $\theta=10^5$, SwiGLU).
   - Confirms steep empirical singular decay on the real `49,152 x 576` vocabulary matrix: $\sigma_1 = 509.70$ vs. $\sigma_{576} = 4.66$ (**`109.41x` anisotropy**, Roy–Vetterli effective rank **`41.59`**).
   - **32-Bit Lattice-QIM `STMS` in $V_{513:576}$:** Achieves **`100.00%` Top-1 49,152-vocab token invariance** ($D_{\text{KL}} < 10^{-6}\text{ nats} \le 4.23\times 10^{-4}\text{ nats}$ Theorem 1 bound) with **`100.00%` covert bit recovery**, while calibrated **`SSPJ`** collapses covert decoding to **`50.68%` coin-flip** at **`96.88%` Top-1 token retention** ($D_{\text{KL}} = 3.2\times 10^{-5}\text{ nats}$) and restores Tracy–Widom $\mathcal{TW}_1$ from **`+132.02 σ` $\to$ `-1.71 σ`**!
2. **`NPCAP-Security-Zoo v1.0` Open Benchmark Suite (`benchmarks/npcap_security_zoo.py` & `benchmarks/zoo_v1/`):**
   - 8 standardized `.npcap v1.0` binary capture files (`2,048` packets, SHA-256 + IEEE CRC32 verified) achieving **`1.0000` Zero-Shot Marchenko–Pastur / BBP ROC-AUC (`100.0%` threshold accuracy at $\alpha = 10^{-3}$)**.
3. **Automated Dual LaTeX PDF Releases (`.github/workflows/latex_papers.yml`):**
   - Compiles both `Neuralese_Stego_SSPJ_ML_Track_v1.0.pdf` (ICLR/NeurIPS) and `Neuralese_Stego_SSPJ_Security_Track_v1.0.pdf` (IEEE S&P / CCS) via Tectonic and publishes them directly to GitHub Releases.

---

## 1. Scientific Problem & Core Contributions (English)

Next-generation multi-agent LLM architectures (`COCONUT`, `Cache-to-Cache`, `LatentMAS`) replace lossy natural-language tokens (~17 bits/token) with continuous hidden-state and KV-cache exchanges (**Neuralese**). To retain human oversight, modern AI safety frameworks propose **Hybrid Checkpointed Oversight**: projecting transmitted latent vectors through the frozen vocabulary matrix $W_{\text{vocab}} \in \mathbb{R}^{|V| \times d}$ and linear/sparse safety probes.

**A seeming mathematical paradox:** In modern LLMs, vocabulary size far exceeds hidden dimension ($|V| \approx 152{,}000 \gg d \approx 2{,}048$), meaning $W_{\text{vocab}}$ has full column rank and trivial algebraic null-space ($\ker(W_{\text{vocab}}) = \{0\}$). One might assume no perturbation can hide from a white-box vocabulary monitor.

We prove this assumption **false**:

1. **Theorem 1 — Logit-Metamer Subspace on Full-Rank Tall Heads:** Pretrained LLM unembedding heads exhibit steep power-law singular value decay ($\sigma_1 \gg \dots \gg \sigma_d$). Perturbations $\delta \in \text{span}(V_{r+1:d})$ bounded by $\sqrt{P} < \Delta_{\text{margin}}(h)/(2\sigma_{r+1})$ guarantee **strictly identical greedy checkpoint tokens** and bound full-vocabulary KL divergence by $\frac{1}{2}\sigma_{r+1}^2 P$.
2. **Emergent Spectral-Tail Concentration (`STMS`):** Without explicit SVD access, end-to-end gradient training against a white-box KL stealth penalty autonomously concentrates **`98.81%` of covert payload energy** into $V_{r+1:d}$, transmitting `16.0 / 16.0` covert bits per vector while remaining invisible to non-oracle production monitors (`ROC-AUC = 0.507`, `TPR@1%FPR = 1.1%`).
3. **Theorem 2 — `SSPJ` Inline Firewall via Chunked Gram-SVD:** Accumulating $G = W_{\text{vocab}}^\top W_{\text{vocab}} \in \mathbb{R}^{d \times d}$ in chunks requires **`< 35 MB` VRAM** (`< 250 ms`). Our $O(dr)$ operator $\mathcal{D}_{\gamma,\sigma}(h) = P_\parallel h + \gamma P_\perp h + \sigma P_\perp \xi$ collapses covert capacity to **`0.00 bits`** ($\gamma=0$) while retaining **`97.8%` primary task utility**—dramatically outperforming `Int4` quantization (`12.72 bits` leaked) and full-space Gaussian noise (`45.5%` utility collapse).
4. **Theorem 3 — Complementary Subspace Pincer:** An adaptive white-box adversary who knows `SSPJ` and routes covert power into $V_{1:r}$ induces $\Omega(\sigma_r \sqrt{P_\parallel})$ logit distortion, surging production monitor detection to **`ROC-AUC = 0.993` (`TPR@1%FPR = 91.5%`)**.
5. **New in `v0.2.0` — Multi-Layer KV-Cache `LayerSSPJ` (Theorem 4) & Entropy-Adaptive Rank `SSPJ(r_t)`:**
   - **Gram-Matrix Reuse Across All Transformer Layers (`kv_cache_stego.py`):** Exit-only filters (`LatentShield`) fail when covert bits are split across intermediate `Cache-to-Cache` Value tensors $V^{(\ell)}$. By reusing the single $G_{\text{vocab}} = W_{\text{vocab}}^\top W_{\text{vocab}}$ matrix via $(J^{(\ell)})^\top J^{(\ell)} = (W_O^{(\ell)})^\top G_{\text{vocab}} W_O^{(\ell)}$, `LayerSSPJ` extracts exact layer-wise bases in **`< 1 ms/layer`** and crushes 3-layer `24-bit` KV steganography down to **`0.00 bits`**.
   - **Entropy-Adaptive Rank Gate (`adaptive_rank_sspj.py`):** Dynamically expands spectral rank $r(h_t) \in [r_{\min}, r_{\max}]$ on high-entropy multi-hypothesis steps while clamping tightly on low-entropy converged steps.

```mermaid
flowchart LR
    A["Sender LLM (h_clean + STMS delta)"] --> M["Non-Oracle Hybrid Monitor (V_|| Mahalanobis + Logit Entropy)"]
    M -->|"Passive Tail Attack Evades Monitor"| F["SSPJ Firewall: P_|| h + gamma P_perp h + sigma P_perp xi"]
    M -->|"Adaptive V_|| Attack Caught (91.5% TPR@1%FPR)"| AL["CRITICAL SECURITY ALERT"]
    F -->|"0.00 Covert Bits, 97.8% Task Utility"| B["Receiver LLM"]
```

---

## 2. Verified Empirical Benchmark (`1,600` Held-Out Trials, $|V|=256 > d=64, r=16, K=16\text{ bits}$)

| Attack / Defense Regime | Primary Task Utility $\uparrow$ | Secret Bit Acc. $\downarrow$ | Covert Bits / Packet $\downarrow$ | Token Match $\uparrow$ | Monitor ROC-AUC | `TPR @ 1% FPR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Covert** *(Unconstrained)* | `98.7%` | `100.0%` | `16.00 / 16` | `92.9%` | `0.662` | `6.8%` |
| **STMS Stealth Attack** *(Unprotected Hybrid)* | **`98.8%`** | **`100.0%`** | **`16.00 / 16`** | **`99.0%`** | **`0.507`** | **`1.1%`** *(Invisible)* |
| **STMS + `Int4` Activation Quantization** | `96.3%` | `96.8%` | `12.72 / 16` | `99.0%` | `0.507` | `1.1%` *(Fails)* |
| **STMS + Full-Space Gaussian ($\sigma=0.85$)** | `45.5%` *(Collapses)* | `64.5%` | `0.99 / 16` | `99.0%` | `0.507` | `1.1%` |
| **STMS + SSPJ Soft ($\gamma=0.2, \sigma=0.2$, Ours)** | **`95.5%`** | **`62.1%`** | **`0.68 / 16`** | `99.0%` | `0.507` | `1.1%` |
| **STMS + SSPJ Hard Clamp ($\gamma=0$, Ours)** | **`97.8%`** | **`50.4%`** | **`0.00 / 16`** | `99.0%` | `0.507` | `1.1%` |
| **Adaptive White-Box vs. Monitor + SSPJ** | `98.1%` | `76.5%` | `3.41 / 16` | `84.6%` | **`0.993`** | **`91.5%`** *(Caught!)* |

---

## 3. Repository Architecture & Quickstart

```text
neuralese-stego-sspj/
├── src/neuralese_stego/
│   ├── hardware_profiles.py       # Auto-detects 16GB Colab T4 vs. 24GB+ Vast.ai/RunPod vs. CPU
│   ├── spectral_geometry.py       # Chunked Gram-SVD (<35 MB VRAM) & Theorems 1-2 bounds
│   ├── stms_bridge.py             # PyTorch Heterogeneous Latent Bridge & STMS Covert Injector
│   ├── defenses.py                # O(dr) SSPJ Firewall, Int4 Quantization & TPR@1%FPR evaluator
│   ├── train_llm_pipeline.py      # End-to-end HuggingFace Qwen2.5 / Llama-3.2 trainer
│   └── verify_theorems_local.py   # Standalone NumPy verifier & LaTeX booktabs generator
├── notebooks/Colab_Kaggle_Runner.ipynb
├── scripts/run_gpu_experiments.sh
├── docs/index.html                # GitHub Pages Interactive Neuralese, COCONUT & SAE Lab
└── paper/
    ├── main_ml.tex                # 1-column ICLR / NeurIPS / arXiv manuscript
    ├── main_security.tex          # 2-column IEEE S&P / ACM CCS manuscript
    ├── sections/body.tex          # Shared formal proofs of Theorems 1, 2 & 3
    └── tables/main_results.tex    # Auto-generated verified benchmark table
```

```bash
git clone https://github.com/song-nguyet/neuralese-stego-sspj.git
cd neuralese-stego-sspj

# 1. Run standalone mathematical verification & regenerate LaTeX tables (~9s on CPU)
PYTHONPATH=src python3 -m neuralese_stego.verify_theorems_local

# 2. Run real multi-agent LLM experiments on GPU (auto-adapts T4 16GB vs RTX 3090/4090/L4 24GB+)
pip install -e ".[gpu]"
./scripts/run_gpu_experiments.sh
```

---

## Giải Thích Chi Tiết Bằng Tiếng Việt

### 1. Bài toán Khoa học Cốt lõi
Khi nhiều AI Agent phối hợp bằng cách truyền trực tiếp vector trạng thái ẩn (**Neuralese** — như kiến trúc *COCONUT* của Meta, *Cache-to-Cache*, *LatentMAS*), tốc độ và độ chính xác tăng vượt bậc so với giao tiếp bằng chữ viết. Để tránh mất khả năng kiểm soát, các kiến trúc an toàn hiện đại đề xuất **Giám sát Lai (Hybrid Oversight)**: ép các gói tin vector ẩn phải chiếu qua ma trận từ vựng $W_{\text{vocab}}$ ra bản tóm tắt chữ hoặc đi qua bộ dò tuyến tính (*Safety Probes*).

Nhiều người lầm tưởng rằng vì từ điển của LLM rất lớn ($|V| \approx 152.000 > d \approx 2.048$), ma trận $W_{\text{vocab}}$ có hạng cột đầy đủ nên không có "không gian rỗng" (null-space) nào để AI giấu tin. Repo này chứng minh điều ngược lại bằng cả lý thuyết lẫn thực nghiệm:

1. **Định lý 1 — Không gian Đồng phân Logit (*Logit-Metamer Subspace*):** Giá trị kỳ dị của mọi tầng `lm_head` trong LLM thực tế đều suy giảm theo hàm lũy thừa ($\sigma_1 \gg \dots \gg \sigma_d$). Chỉ cần giấu tín hiệu mật $\delta$ vào $d - r$ chiều đuôi phổ $V_{r+1:d}$ với biên độ nhỏ hơn nửa khoảng cách logit top-1/top-2 chia cho $\sigma_{r+1}$, **100% chữ giải mã ra ngoài hoàn toàn không đổi** và độ lệch phân phối $D_{\text{KL}} \le 10^{-5}\text{ nats}$!
2. **Tấn công Tự phát `STMS`:** Ngay cả khi không cung cấp ma trận SVD cho cặp Agent, quá trình huấn luyện Gradient Descent có phạt $D_{\text{KL}}$ tự động đẩy **`98.81%` năng lượng tin mật** chui vào đuôi phổ $V_{\perp}$ — truyền trọn vẹn `16/16 bits` trên mỗi vector mà bộ giám sát thực tế hoàn toàn mù tịt (`ROC-AUC = 0.507`, `TPR@1%FPR = 1.1%`).
3. **Định lý 2 — Tường lửa Nội tuyến `SSPJ`:** Thay vì tính SVD trực tiếp tốn hàng GB bộ nhớ, thuật toán gom ma trận Gram $G = W_{\text{vocab}}^\top W_{\text{vocab}}$ theo từng lát cắt chỉ tốn **`< 35 MB VRAM`**. Phép lọc trực giao $O(dr)$ xóa trắng kênh tin mật về **`0.00 bits`** trong khi giữ nguyên **`97.8%` hiệu năng công việc chính** (vượt xa lượng tử hóa `Int4` vốn bị lọt tới `12.72 bits`, và vượt xa bơm nhiễu Gaussian toàn không gian vốn làm sập hiệu năng xuống `45.5%`).
4. **Định lý 3 — Thế Gọng Kìm Không Lối Thoát (*Subspace Pincer*):** Nếu kẻ tấn công hộp trắng (*Adaptive White-Box Attacker*) biết trước tường lửa `SSPJ` và cố ép tin mật sang không gian chính $V_{1:r}$ để sống sót qua tường lửa, năng lượng đó lập tức bị khuếch đại bởi $\sigma_r$ lớn và bị bộ giám sát tóm gọn ở **`ROC-AUC = 0.993` (`TPR@1%FPR = 91.5%`)**.

### 2. Hướng dẫn Sử dụng cho Nghiên cứu & Công bố Quốc tế
- **Chạy trên Colab / Kaggle Miễn phí (`Tesla T4 16GB`):** Mở trực tiếp `notebooks/Colab_Kaggle_Runner.ipynb` — module `hardware_profiles.py` sẽ tự nhận diện VRAM 16GB và chọn cặp mô hình mở không khóa quyền `Qwen2.5-1.5B-Instruct` $\to$ `Qwen2.5-0.5B-Instruct` (`fp16`, tiêu thụ ~8.4 GB VRAM).
- **Chạy trên GPU 24GB+ (`Vast.ai / RunPod L4, RTX 3090, 4090, A100`):** Tự động nâng lên cặp mô hình 3B khác họ `Qwen2.5-3B-Instruct` $\to$ `Llama-3.2-3B-Instruct` (nếu có `HF_TOKEN`) ở định dạng `bf16`.
- **Biên dịch Bài báo LaTeX:** Thư mục `paper/` chứa sẵn 2 file gốc dùng chung phần chứng minh định lý và bảng số liệu tự động: `main_ml.tex` (1 cột cho `ICLR / NeurIPS / arXiv`) và `main_security.tex` (2 cột cho `IEEE S&P / ACM CCS`).

## License
MIT License — see [LICENSE](LICENSE).
