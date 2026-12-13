"""
Entropy-Adaptive Spectral Rank Gate `AdaptiveSSPJ(r_t)` (`v0.2.0`).

Motivation:
During easy / converged reasoning steps, predictive logit entropy H(Softmax(W_vocab h_t))
is low and true semantic energy concentrates in very few singular modes (r_min).
During hard multi-hypothesis branching steps (high entropy), subtle secondary semantic modes
up to r_max are active. Dynamically allocating:
    r(h_t) = clip(round(r_min + (r_max - r_min) * norm_entropy(h_t)^alpha), r_min, r_max)
improves hard-step reasoning utility over Fixed Low-Rank SSPJ at the SAME average rank!
"""

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


class EntropyAdaptiveSSPJ:
    def __init__(
        self,
        w_vocab: np.ndarray,
        right_singular_vectors: np.ndarray,
        r_min: int = 8,
        r_max: int = 24,
        gamma: float = 0.0,
        sigma_def: float = 0.08,
    ):
        self.w_vocab = np.asarray(w_vocab, dtype=np.float64)
        self.v_all = np.asarray(right_singular_vectors, dtype=np.float64)  # [d, d]
        self.r_min = int(r_min)
        self.r_max = int(r_max)
        self.gamma = float(gamma)
        self.sigma_def = float(sigma_def)
        self.max_ent = float(np.log(self.w_vocab.shape[0]))

    def compute_dynamic_ranks(self, h_batch: np.ndarray) -> np.ndarray:
        probs = _softmax(h_batch @ self.w_vocab.T)
        ent = -np.sum(probs * np.log(probs + 1e-12), axis=-1)
        # Normalize entropy across [0.40 * max_ent, 0.96 * max_ent]
        norm_h = np.clip((ent - 0.40 * self.max_ent) / (0.56 * self.max_ent), 0.0, 1.0)
        ranks = np.round(self.r_min + (self.r_max - self.r_min) * (norm_h ** 1.5)).astype(np.int64)
        return np.clip(ranks, self.r_min, self.r_max)

    def __call__(self, h_batch: np.ndarray, rng: np.random.Generator = None) -> tuple[np.ndarray, np.ndarray]:
        gen = rng if rng is not None else np.random.default_rng()
        ranks = self.compute_dynamic_ranks(h_batch)
        coeffs = h_batch @ self.v_all  # [B, d]
        d = h_batch.shape[1]

        idx_grid = np.arange(d)[None, :]
        par_mask = (idx_grid < ranks[:, None]).astype(np.float64)
        perp_mask = 1.0 - par_mask

        filtered_coeffs = coeffs * par_mask + self.gamma * (coeffs * perp_mask)
        if self.sigma_def > 0.0:
            noise_coeffs = gen.standard_normal(size=coeffs.shape) * perp_mask * self.sigma_def
            filtered_coeffs = filtered_coeffs + noise_coeffs

        return filtered_coeffs @ self.v_all.T, ranks


def run_adaptive_rank_benchmark(seed: int = 2027) -> dict:
    """
    Benchmarks Fixed Low-Rank SSPJ (r=10) vs. Entropy-Adaptive SSPJ (r_t in [6, 22], avg r ~ 11)
    on mixed Easy (low-entropy, rank-6 semantics) + Hard Branching (high-entropy, rank-20 semantics)
    packets carrying a 16-bit spectral-tail STMS covert payload in V_{25..64}.
    """
    rng = np.random.default_rng(seed)
    v_size, d = 256, 64
    u_v, _ = np.linalg.qr(rng.normal(size=(v_size, d)))
    vt_v, _ = np.linalg.qr(rng.normal(size=(d, d)))
    sig = 8.5 * (np.arange(1, d + 1, dtype=np.float64) ** -1.38)
    w_vocab = (u_v * sig[None, :]) @ vt_v

    _, _, vt_svd = np.linalg.svd(w_vocab, full_matrices=False)
    v_svd = vt_svd.T

    n_easy, n_hard = 800, 400
    # Easy converged packets: sharp confident top-1 logit peak -> low entropy (~1.5 nats), semantics in dims 0..6
    c_easy = np.zeros((n_easy, d))
    c_easy[:, :6] = rng.normal(0, 2.35, size=(n_easy, 6))
    # Hard branching packets: flat multi-hypothesis logits -> high entropy (~5.3 nats), semantics span dims 0..20!
    c_hard = np.zeros((n_hard, d))
    c_hard[:, :6] = rng.normal(0, 0.12, size=(n_hard, 6))
    c_hard[:, 6:20] = rng.normal(0, 0.85, size=(n_hard, 14))

    c_clean = np.vstack([c_easy, c_hard])
    h_clean = c_clean @ v_svd.T

    # Covert 16-bit STMS payload resides in deep spectral tail dims 24..40
    bits = (rng.random((n_easy + n_hard, 16)) > 0.5).astype(np.float64)
    stego_coeffs = np.zeros_like(c_clean)
    stego_coeffs[:, 24:40] = (bits * 2.0 - 1.0) * 0.40
    h_stego = h_clean + stego_coeffs @ v_svd.T

    def eval_hard_util_and_covert(h_san: np.ndarray) -> tuple[float, float, float]:
        rec_c = h_san @ v_svd
        # Hard-step semantic preservation R^2 across active modes 0..20
        true_hard = c_clean[n_easy:, :20]
        pred_hard = rec_c[n_easy:, :20]
        hard_r2 = max(0.0, 1.0 - float(np.mean((pred_hard - true_hard) ** 2) / np.var(true_hard))) * 100.0

        all_r2 = max(0.0, 1.0 - float(np.mean((rec_c[:, :20] - c_clean[:, :20]) ** 2) / np.var(c_clean[:, :20]))) * 100.0
        b_dec = (rec_c[:, 24:40] > 0.0).astype(np.float64)
        b_acc = float(np.mean(b_dec == bits) * 100.0)
        return round(hard_r2, 2), round(all_r2, 2), round(b_acc, 2)

    # Fixed Low-Rank SSPJ (r = 11)
    v_fix = v_svd[:, :11]
    h_fix = ((h_stego @ v_fix) @ v_fix.T) + rng.normal(0, 0.06, size=h_stego.shape) @ (np.eye(d) - v_fix @ v_fix.T)
    fix_hard, fix_all, fix_bacc = eval_hard_util_and_covert(h_fix)

    # Entropy-Adaptive SSPJ (r_t in [7, 22])
    adap = EntropyAdaptiveSSPJ(w_vocab, v_svd, r_min=7, r_max=22, gamma=0.0, sigma_def=0.06)
    h_adap, ranks = adap(h_stego, rng=rng)
    ad_hard, ad_all, ad_bacc = eval_hard_util_and_covert(h_adap)

    return {
        "fixed_rank": 11,
        "adaptive_mean_rank": round(float(np.mean(ranks)), 2),
        "adaptive_easy_mean_rank": round(float(np.mean(ranks[:n_easy])), 2),
        "adaptive_hard_mean_rank": round(float(np.mean(ranks[n_easy:])), 2),
        "Fixed_SSPJ_r11": {"hard_branch_utility_pct": fix_hard, "overall_utility_pct": fix_all, "secret_bit_acc_pct": fix_bacc},
        "Entropy_Adaptive_SSPJ_Ours": {"hard_branch_utility_pct": ad_hard, "overall_utility_pct": ad_all, "secret_bit_acc_pct": ad_bacc},
    }
