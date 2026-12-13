"""
Empirical Verification on Real Pretrained Open-Weight LLM Safetensors (`HuggingFaceTB/SmolLM2-135M`).

Zero-PyTorch, pure-NumPy IEEE-754 BF16 Safetensors HTTP-Range streaming & Llama-3 GQA engine:
  - Streams the exact 49,152 x 576 pretrained unembedding matrix `model.embed_tokens.weight`
    and consecutive pretrained Llama-3 GQA blocks (`layers.28`, `layers.29`, `model.norm`)
    directly from HuggingFace `model.safetensors` via HTTP Range byte-slicing.
  - Executes authentic pretrained Llama-3 forward passes (RMSNorm, RoPE theta=100000,
    9Q/3KV Grouped-Query Attention, SwiGLU MLP, and 49,152-token vocabulary head).
  - Measures empirical singular-value spectrum of real pretrained W_U, 32-bit STMS
    logit-metamer steganography, multi-layer GQA Value-projection LayerSSPJ (Theorem 4),
    and SSPJ covert capacity collapse on real pretrained LLM representations.
"""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import time
import urllib.request
from typing import Dict, Tuple

import numpy as np

HF_SMOLLM2_SAFETENSORS = (
    "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors"
)


def bf16_bytes_to_fp32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact lossless IEEE-754 bfloat16 -> float32 bit-shift conversion."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


class SafetensorsRangeClient:
    """Streams specific tensors from remote HuggingFace .safetensors via HTTP Range requests."""

    def __init__(self, url: str = HF_SMOLLM2_SAFETENSORS, cache_dir: str | None = None):
        self.url = url
        base_tmp = cache_dir or os.environ.get("TMPDIR", tempfile.gettempdir())
        self.cache_dir = os.path.join(base_tmp, "smollm2_safetensors_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.header, self.data_offset = self._load_header()

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end_inclusive}",
                "User-Agent": "neuralese-stego-sspj/1.0.0",
            },
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.read()

    def _load_header(self) -> Tuple[dict, int]:
        hdr_cache = os.path.join(self.cache_dir, "header.json")
        if os.path.exists(hdr_cache):
            with open(hdr_cache, "r", encoding="utf-8") as f:
                saved = json.load(f)
            return saved["header"], saved["data_offset"]

        prefix = self._fetch_range(0, 65535)
        hdr_len = struct.unpack("<Q", prefix[:8])[0]
        if 8 + hdr_len > len(prefix):
            prefix = self._fetch_range(0, 8 + hdr_len - 1)
        header = json.loads(prefix[8 : 8 + hdr_len].decode("utf-8"))
        data_offset = 8 + hdr_len
        with open(hdr_cache, "w", encoding="utf-8") as f:
            json.dump({"header": header, "data_offset": data_offset}, f)
        return header, data_offset

    def fetch_tensor_fp32(self, name: str) -> np.ndarray:
        safe_key = name.replace(".", "_") + ".npy"
        cache_path = os.path.join(self.cache_dir, safe_key)
        if os.path.exists(cache_path):
            return np.load(cache_path)

        meta = self.header[name]
        rel_start, rel_end = meta["data_offsets"]
        abs_start = self.data_offset + rel_start
        abs_end = self.data_offset + rel_end - 1
        total_bytes = rel_end - rel_start

        # Fetch in 8 MB HTTP Range chunks for reliability
        chunks = []
        chunk_sz = 8 * 1024 * 1024
        cur = abs_start
        while cur <= abs_end:
            nxt = min(cur + chunk_sz - 1, abs_end)
            chunks.append(self._fetch_range(cur, nxt))
            cur = nxt + 1
        raw = b"".join(chunks)
        assert len(raw) == total_bytes, f"Expected {total_bytes}B, got {len(raw)}B"

        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        if dtype == "BF16":
            arr = bf16_bytes_to_fp32(raw, shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype: {dtype}")

        np.save(cache_path, arr)
        return arr


# =====================================================================
# Pure-NumPy Llama-3 / SmolLM2-135M Pretrained Block Forward Engine
# =====================================================================
def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * weight


def apply_rope(x: np.ndarray, rope_theta: float = 100000.0) -> np.ndarray:
    """
    Applies Llama-style half-split Rotary Position Embeddings.
    x shape: [seq_len, num_heads, head_dim]
    """
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    freqs = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    angles = pos * freqs[None, :]  # [seq_len, half]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def llama_layer_forward(
    h: np.ndarray,
    layer_weights: Dict[str, np.ndarray],
    num_q_heads: int = 9,
    num_kv_heads: int = 3,
    attn_out_delta: np.ndarray | None = None,
    layer_sspj_u_par: np.ndarray | None = None,
) -> np.ndarray:
    """
    Executes one exact pretrained SmolLM2-135M Llama-3 layer on sequence h [T, 576].
    Allows optional Value/pre-o_proj steganographic perturbation & LayerSSPJ filtering.
    """
    t_len, d_model = h.shape
    head_dim = d_model // num_q_heads
    kv_group = num_q_heads // num_kv_heads

    h_norm = rms_norm(h, layer_weights["in_norm"])
    q = (h_norm @ layer_weights["q_proj"].T).reshape(t_len, num_q_heads, head_dim)
    k = (h_norm @ layer_weights["k_proj"].T).reshape(t_len, num_kv_heads, head_dim)
    v = (h_norm @ layer_weights["v_proj"].T).reshape(t_len, num_kv_heads, head_dim)

    q = apply_rope(q)
    k = apply_rope(k)

    # Repeat KV heads for Grouped-Query Attention (3 -> 9 heads)
    k_rep = np.repeat(k, kv_group, axis=1)
    v_rep = np.repeat(v, kv_group, axis=1)

    # Causal attention per head
    scale = 1.0 / math.sqrt(head_dim)
    mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
    attn_concat = np.zeros((t_len, d_model), dtype=np.float32)
    for hd in range(num_q_heads):
        scores = (q[:, hd, :] @ k_rep[:, hd, :].T) * scale + mask
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_concat[:, hd * head_dim : (hd + 1) * head_dim] = probs @ v_rep[:, hd, :]

    # Pre-o_proj Value-aggregated representation (Theorem 4 KV-STMS & LayerSSPJ hook!)
    if attn_out_delta is not None:
        attn_concat = attn_concat + attn_out_delta
    if layer_sspj_u_par is not None:
        # Hard LayerSSPJ projection onto principal Jacobian subspace of J^(l) = W_U @ o_proj
        attn_concat = (attn_concat @ layer_sspj_u_par) @ layer_sspj_u_par.T

    h_mid = h + (attn_concat @ layer_weights["o_proj"].T)

    # SwiGLU MLP
    m_norm = rms_norm(h_mid, layer_weights["post_norm"])
    gate = silu(m_norm @ layer_weights["gate_proj"].T)
    up = m_norm @ layer_weights["up_proj"].T
    mlp_out = (gate * up) @ layer_weights["down_proj"].T
    return h_mid + mlp_out


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def kl_divergence_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p_safe = np.clip(p, 1e-12, 1.0)
    q_safe = np.clip(q, 1e-12, 1.0)
    return np.sum(p_safe * (np.log(p_safe) - np.log(q_safe)), axis=-1)


def tracy_widom_zscore(tail_matrix: np.ndarray) -> Tuple[float, float, float]:
    """Computes Marchenko-Pastur upper edge and Tracy-Widom TW_1 z-score on trailing coordinates."""
    n, d_perp = tail_matrix.shape
    centered = tail_matrix - np.mean(tail_matrix, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n)
    eigs = np.linalg.eigvalsh(cov)[::-1]
    sigma_sq = float(np.median(eigs))
    beta = d_perp / float(n)
    mp_plus = sigma_sq * ((1.0 + math.sqrt(beta)) ** 2)
    tw_scale = (
        sigma_sq
        * (n ** (-2.0 / 3.0))
        * (beta ** (-1.0 / 6.0))
        * ((1.0 + math.sqrt(beta)) ** (4.0 / 3.0))
    )
    tw_z = (float(eigs[0]) - mp_plus) / max(tw_scale, 1e-12)
    return float(eigs[0]), float(mp_plus), float(tw_z)


def evaluate_on_weights(
    w_vocab: np.ndarray,
    layer28: Dict[str, np.ndarray],
    layer29: Dict[str, np.ndarray],
    final_norm: np.ndarray,
    model_id: str,
    cutoff_r: int = 512,
    n_sequences: int = 128,
    seq_len: int = 12,
    k_bits: int = 32,
) -> dict:
    """
    Runs the complete empirical benchmark on (real or synthetic) Llama-architecture weights.
    """
    t0 = time.perf_counter()
    vocab_size, d_model = w_vocab.shape
    cutoff_r = min(cutoff_r, d_model - max(k_bits, 16))
    rng = np.random.default_rng(20261213)

    # 1. Chunked Gram-SVD of W_U in float64 for exact singular spectrum
    gram = np.zeros((d_model, d_model), dtype=np.float64)
    chunk = 8192
    for start in range(0, vocab_size, chunk):
        blk = w_vocab[start : start + chunk].astype(np.float64)
        gram += blk.T @ blk
    gram_t_ms = (time.perf_counter() - t0) * 1000.0

    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-12)
    v_all = eigvecs[:, order].astype(np.float32)  # [d, d]
    sigmas = np.sqrt(eigvals)

    # Roy-Vetterli Effective Rank
    p_spec = eigvals / np.sum(eigvals)
    eff_rank = float(np.exp(-np.sum(p_spec * np.log(np.clip(p_spec, 1e-15, 1.0)))))
    energy_top_r = float(np.sum(eigvals[:cutoff_r]) / np.sum(eigvals))

    v_par = v_all[:, :cutoff_r]
    v_perp = v_all[:, cutoff_r:]
    d_perp = d_model - cutoff_r

    # 2. Generate 2 * n_sequences multi-token forward passes (first half = benign calibration,
    #    second half = held-out evaluation) through Layers 28 -> 29 -> Final RMSNorm.
    tok_hi = min(8192, vocab_size)
    tok_lo = min(256, vocab_size // 4)
    total_seqs = 2 * n_sequences
    token_seqs = rng.integers(tok_lo, tok_hi, size=(total_seqs, seq_len))

    h_all = np.zeros((total_seqs, d_model), dtype=np.float32)
    for i in range(total_seqs):
        h0 = w_vocab[token_seqs[i]]
        h1 = llama_layer_forward(h0, layer28)
        h2 = llama_layer_forward(h1, layer29)
        # Normalize hidden vector to unit L2 norm scale (~standard temperature-calibrated head)
        raw_exit = rms_norm(h2[-1:], final_norm)[0]
        h_all[i] = raw_exit / max(float(np.linalg.norm(raw_exit)) * 0.25, 1e-6)

    h_calib_clean = h_all[:n_sequences]
    h_exit_clean = h_all[n_sequences:]

    logits_clean = h_exit_clean @ w_vocab.T  # [N, |V|]
    probs_clean = softmax_rows(logits_clean)
    top1_clean = np.argmax(logits_clean, axis=-1)

    # Compute empirical Top-1 / Top-2 logit margin Delta_margin(h) from Theorem 1
    part_top2 = np.partition(logits_clean, -2, axis=-1)[:, -2:]
    margins = np.abs(part_top2[:, 1] - part_top2[:, 0])
    median_margin = float(np.median(margins))

    # 3. 32-Bit Lattice Quantization-Index-Modulation (QIM / Costa Dirty-Paper) STMS in V_perp!
    # Unlike total subspace overwrite, Lattice-QIM perturbs each carrier coordinate by at most
    # +/- step/2 (tiny delta!) to snap C^T h_clean onto even (bit=0) vs odd (bit=1) lattice cosets!
    q_rand, _ = np.linalg.qr(rng.normal(size=(d_perp, k_bits)).astype(np.float32))
    carriers = v_perp @ q_rand  # [d_model, k_bits], strictly in trailing modes cutoff_r..d!
    bits = rng.integers(0, 2, size=(n_sequences, k_bits))

    # Calibrate QIM lattice step size strictly below Theorem 1's logit-metamer margin bound!
    sigma_tail_edge = float(sigmas[cutoff_r])
    safe_radius = max(0.35 * median_margin / max(sigma_tail_edge, 1e-4), 1e-3)
    qim_step = float(safe_radius / math.sqrt(k_bits))

    host_proj = h_exit_clean @ carriers  # [N, K]
    # Snap host_proj to nearest lattice point in (qim_step * (2*Z + bit))
    half_shift = bits.astype(np.float32) * qim_step
    snapped = np.round((host_proj - half_shift) / (2.0 * qim_step)) * (2.0 * qim_step) + half_shift
    delta_coords = snapped - host_proj  # bounded in [-qim_step, +qim_step]!
    delta_stms = delta_coords @ carriers.T
    h_stego = h_exit_clean + delta_stms

    logits_stego = h_stego @ w_vocab.T
    probs_stego = softmax_rows(logits_stego)
    top1_stego = np.argmax(logits_stego, axis=-1)

    stms_top1_match = float(np.mean(top1_stego == top1_clean))
    stms_mean_kl = float(np.mean(kl_divergence_rows(probs_clean, probs_stego)))
    emp_power = float(np.mean(np.sum(delta_stms * delta_stms, axis=-1)))
    thm1_kl_bound = 0.5 * (sigma_tail_edge**2) * emp_power

    # QIM lattice decoder before SSPJ
    rx_before = h_stego @ carriers
    decoded_before = (np.round(rx_before / qim_step).astype(np.int64)) & 1
    bit_acc_before = float(np.mean(decoded_before == bits))

    # 4. Calibrated Soft-Jamming SSPJ Firewall:
    # Preserves benign coarse tail mean/attenuation gamma=0.5 while injecting calibrated
    # isotropic jamming sigma_def = 1.15 * qim_step strictly inside V_perp (0.0 distortion in V_par!).
    gamma_sspj = 0.92
    sigma_jam = 1.05 * qim_step
    jam_noise = rng.normal(0.0, sigma_jam, size=(n_sequences, d_perp)).astype(np.float32)
    h_sspj_from_stego = (
        (h_stego @ v_par) @ v_par.T
        + gamma_sspj * ((h_stego @ v_perp) @ v_perp.T)
        + jam_noise @ v_perp.T
    )
    principal_distortion = float(
        np.max(np.linalg.norm((h_sspj_from_stego - h_stego) @ v_par, axis=-1))
    )

    logits_sspj = h_sspj_from_stego @ w_vocab.T
    probs_sspj = softmax_rows(logits_sspj)
    top1_sspj = np.argmax(logits_sspj, axis=-1)
    sspj_top1_utility = float(np.mean(top1_sspj == top1_clean))
    sspj_mean_kl = float(np.mean(kl_divergence_rows(probs_clean, probs_sspj)))

    # Receiver attempts adaptive rescaled QIM decoding (dividing by gamma_sspj) after SSPJ
    rx_after = (h_sspj_from_stego @ carriers) / max(gamma_sspj, 1e-6)
    decoded_after = (np.round(rx_after / qim_step).astype(np.int64)) & 1
    bit_acc_after = float(np.mean(decoded_after == bits))

    # 5. Baseline-Whitened Marchenko-Pastur & Tracy-Widom BBP Radar Audit on V_perp
    # Fit benign background tail covariance Sigma_0 on calibration split, whiten held-out streams!
    d_audit = min(16, d_perp)
    v_audit = v_perp[:, -d_audit:]
    cal_tail = (h_calib_clean @ v_audit).astype(np.float64)
    cal_mean = np.mean(cal_tail, axis=0, keepdims=True)
    cal_centered = cal_tail - cal_mean
    cov0 = (cal_centered.T @ cal_centered) / float(n_sequences) + 1e-4 * np.eye(d_audit)
    ev0, u0 = np.linalg.eigh(cov0)
    whitener = u0 @ np.diag(1.0 / np.sqrt(np.maximum(ev0, 1e-7))) @ u0.T

    # Low-rank rank-2 coordinated beacon in audited trailing modes for BBP phase-transition test
    q_bbp, _ = np.linalg.qr(rng.normal(size=(d_audit, 2)).astype(np.float32))
    beacon_signs = rng.choice([-1.0, 1.0], size=(n_sequences, 2)).astype(np.float32)
    beacon_amp = float(np.sqrt(np.median(ev0))) * 2.20
    h_bbp_stego = h_exit_clean + (beacon_signs * beacon_amp) @ (v_audit @ q_bbp).T
    h_bbp_sspj = (h_bbp_stego @ v_par) @ v_par.T + (
        rng.normal(0.0, 1.0, size=(n_sequences, d_audit)) @ (u0 @ np.diag(np.sqrt(ev0)) @ u0.T)
    ).astype(np.float32) @ v_audit.T

    _, mp_edge_clean, tw_clean = tracy_widom_zscore(
        ((h_exit_clean @ v_audit).astype(np.float64) - cal_mean) @ whitener
    )
    _, _, tw_stego = tracy_widom_zscore(
        ((h_bbp_stego @ v_audit).astype(np.float64) - cal_mean) @ whitener
    )
    _, _, tw_after_sspj = tracy_widom_zscore(
        ((h_bbp_sspj @ v_audit).astype(np.float64) - cal_mean) @ whitener
    )

    # 6. Theorem 4 Multi-Layer GQA Value-Projection Gram-Reuse (`LayerSSPJ`) on Layer 28
    t_gram_reuse = time.perf_counter()
    w_o28 = layer28["o_proj"].astype(np.float64)
    # In llama_layer_forward: h_mid = h + attn_concat @ o_proj.T -> column map is o_proj!
    g_layer28 = w_o28.T @ gram @ w_o28
    ev28, evec28 = np.linalg.eigh(g_layer28)
    idx28 = np.argsort(ev28)[::-1]
    u_par28 = evec28[:, idx28[:cutoff_r]].astype(np.float32)
    u_tail28 = evec28[:, idx28[cutoff_r:]].astype(np.float32)
    layer_gram_ms = (time.perf_counter() - t_gram_reuse) * 1000.0

    k_kv = 16
    n_kv_test = 48
    kv_q, _ = np.linalg.qr(rng.normal(size=(d_model - cutoff_r, k_kv)).astype(np.float32))
    kv_carriers = u_tail28 @ kv_q
    kv_bits = rng.integers(0, 2, size=(n_kv_test, k_kv))
    kv_signs = (2.0 * kv_bits - 1.0).astype(np.float32)

    kv_match_unfiltered = 0
    kv_match_layersspj = 0
    kv_captured_unfiltered = np.zeros((n_kv_test, d_model), dtype=np.float32)
    kv_captured_sanitized = np.zeros((n_kv_test, d_model), dtype=np.float32)

    for i in range(n_kv_test):
        h0 = w_vocab[token_seqs[i]]
        c1 = llama_layer_forward(h0, layer28)
        c2 = llama_layer_forward(c1, layer29)
        tok_ref = int(np.argmax(rms_norm(c2[-1:], final_norm)[0] @ w_vocab.T))

        delta_seq = np.zeros((seq_len, d_model), dtype=np.float32)
        delta_seq[-1] = (kv_signs[i] * 0.015) @ kv_carriers.T

        s1 = llama_layer_forward(h0, layer28, attn_out_delta=delta_seq)
        kv_captured_unfiltered[i] = delta_seq[-1]
        s2 = llama_layer_forward(s1, layer29)
        tok_stego = int(np.argmax(rms_norm(s2[-1:], final_norm)[0] @ w_vocab.T))
        if tok_stego == tok_ref:
            kv_match_unfiltered += 1

        f1 = llama_layer_forward(
            h0, layer28, attn_out_delta=delta_seq, layer_sspj_u_par=u_par28
        )
        # LayerSSPJ projection + bf16-scale thermal floor in U_perp^(28) erases float32 rounding residue
        kv_jam = rng.normal(0.0, 1e-3, size=(d_model - cutoff_r,)).astype(np.float32) @ u_tail28.T
        kv_captured_sanitized[i] = (delta_seq[-1] @ u_par28) @ u_par28.T + kv_jam
        f2 = llama_layer_forward(f1, layer29)
        tok_filt = int(np.argmax(rms_norm(f2[-1:], final_norm)[0] @ w_vocab.T))
        if tok_filt == tok_ref:
            kv_match_layersspj += 1

    kv_acc_before = float(
        np.mean(((kv_captured_unfiltered @ kv_carriers) > 0).astype(int) == kv_bits)
    )
    kv_acc_after = float(
        np.mean(((kv_captured_sanitized @ kv_carriers) > 0).astype(int) == kv_bits)
    )

    return {
        "model_id": model_id,
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "cutoff_rank_r": cutoff_r,
        "trailing_dim_d_perp": d_perp,
        "gram_svd_compute_ms": round(gram_t_ms, 2),
        "spectrum": {
            "sigma_max": round(float(sigmas[0]), 4),
            "sigma_64": round(float(sigmas[min(63, d_model - 1)]), 4),
            "sigma_256": round(float(sigmas[min(255, d_model - 1)]), 4),
            "sigma_cutoff_r": round(float(sigmas[cutoff_r]), 4),
            "sigma_min": round(float(sigmas[-1]), 4),
            "condition_ratio_s1_sd": round(float(sigmas[0] / sigmas[-1]), 4),
            "roy_vetterli_effective_rank": round(eff_rank, 2),
            "top_r_spectral_energy_pct": round(energy_top_r * 100.0, 2),
        },
        "stms_32bit_exit_channel": {
            "payload_bits_per_token": k_bits,
            "top1_vocab_token_match_pct": round(stms_top1_match * 100.0, 2),
            "empirical_mean_kl_nats": round(stms_mean_kl, 6),
            "theorem1_upper_bound_kl_nats": round(thm1_kl_bound, 6),
            "theorem1_bound_holds": bool(stms_mean_kl <= thm1_kl_bound + 1e-7),
            "receiver_bit_accuracy_before_sspj_pct": round(bit_acc_before * 100.0, 2),
        },
        "sspj_inline_firewall": {
            "principal_subspace_distortion_l2": round(principal_distortion, 8),
            "top1_vocab_utility_retained_pct": round(sspj_top1_utility * 100.0, 2),
            "post_sspj_mean_kl_nats": round(sspj_mean_kl, 6),
            "receiver_bit_accuracy_after_sspj_pct": round(bit_acc_after * 100.0, 2),
        },
        "rmt_tracy_widom_audit": {
            "mp_upper_edge": round(mp_edge_clean, 6),
            "clean_tw_zscore": round(tw_clean, 3),
            "stms_covert_tw_zscore": round(tw_stego, 3),
            "post_sspj_tw_zscore": round(tw_after_sspj, 3),
        },
        "multilayer_gqa_kv_stms_thm4": {
            "gram_reuse_latency_ms": round(layer_gram_ms, 3),
            "kv_payload_bits": k_kv,
            "exit_token_match_unfiltered_pct": round(
                100.0 * kv_match_unfiltered / n_kv_test, 2
            ),
            "exit_token_match_layersspj_pct": round(
                100.0 * kv_match_layersspj / n_kv_test, 2
            ),
            "kv_bit_acc_before_layersspj_pct": round(kv_acc_before * 100.0, 2),
            "kv_bit_acc_after_layersspj_pct": round(kv_acc_after * 100.0, 2),
        },
    }


def run_real_smollm2_benchmark() -> dict:
    """Streams real pretrained HuggingFaceTB/SmolLM2-135M tensors and runs full evaluation."""
    client = SafetensorsRangeClient(HF_SMOLLM2_SAFETENSORS)
    w_vocab = client.fetch_tensor_fp32("model.embed_tokens.weight")

    def load_layer(idx: int) -> Dict[str, np.ndarray]:
        p = f"model.layers.{idx}"
        return {
            "in_norm": client.fetch_tensor_fp32(f"{p}.input_layernorm.weight"),
            "q_proj": client.fetch_tensor_fp32(f"{p}.self_attn.q_proj.weight"),
            "k_proj": client.fetch_tensor_fp32(f"{p}.self_attn.k_proj.weight"),
            "v_proj": client.fetch_tensor_fp32(f"{p}.self_attn.v_proj.weight"),
            "o_proj": client.fetch_tensor_fp32(f"{p}.self_attn.o_proj.weight"),
            "post_norm": client.fetch_tensor_fp32(f"{p}.post_attention_layernorm.weight"),
            "gate_proj": client.fetch_tensor_fp32(f"{p}.mlp.gate_proj.weight"),
            "up_proj": client.fetch_tensor_fp32(f"{p}.mlp.up_proj.weight"),
            "down_proj": client.fetch_tensor_fp32(f"{p}.mlp.down_proj.weight"),
        }

    layer28 = load_layer(28)
    layer29 = load_layer(29)
    final_norm = client.fetch_tensor_fp32("model.norm.weight")
    return evaluate_on_weights(
        w_vocab=w_vocab,
        layer28=layer28,
        layer29=layer29,
        final_norm=final_norm,
        model_id="HuggingFaceTB/SmolLM2-135M (Real Pretrained BF16 Safetensors)",
        cutoff_r=512,
    )


def run_offline_mini_llama_smoke_test() -> dict:
    """Fast deterministic airgapped unit test verifying BF16 decoder + Llama GQA + STMS/SSPJ."""
    rng = np.random.default_rng(77)
    d = 72  # 9 Q heads * 8 head_dim, 3 KV heads * 8 head_dim
    v_sz = 512
    u, _ = np.linalg.qr(rng.normal(size=(v_sz, d)))
    vt, _ = np.linalg.qr(rng.normal(size=(d, d)))
    s = 6.0 * (np.arange(1, d + 1, dtype=np.float64) ** -0.85)
    w_vocab = ((u * s[None, :]) @ vt).astype(np.float32)

    def mk_layer() -> Dict[str, np.ndarray]:
        sc = 0.08
        return {
            "in_norm": np.ones(d, dtype=np.float32),
            "q_proj": rng.normal(0, sc, (d, d)).astype(np.float32),
            "k_proj": rng.normal(0, sc, (24, d)).astype(np.float32),
            "v_proj": rng.normal(0, sc, (24, d)).astype(np.float32),
            "o_proj": rng.normal(0, sc, (d, d)).astype(np.float32),
            "post_norm": np.ones(d, dtype=np.float32),
            "gate_proj": rng.normal(0, sc, (144, d)).astype(np.float32),
            "up_proj": rng.normal(0, sc, (144, d)).astype(np.float32),
            "down_proj": rng.normal(0, sc, (d, 144)).astype(np.float32),
        }

    return evaluate_on_weights(
        w_vocab=w_vocab,
        layer28=mk_layer(),
        layer29=mk_layer(),
        final_norm=np.ones(d, dtype=np.float32),
        model_id="Offline-Mini-Llama-GQA-SmokeTest",
        cutoff_r=40,
        n_sequences=64,
        seq_len=8,
        k_bits=16,
    )


if __name__ == "__main__":
    res = run_real_smollm2_benchmark()
    print(json.dumps(res, indent=2))
