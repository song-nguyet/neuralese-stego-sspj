"""
Spectral Geometry of Tall LLM Unembedding Matrices (W_vocab in R^{|V| x d}).

Key Engineering Insight:
In modern LLMs (e.g., Qwen2.5 |V|=151,936, Llama-3.2 |V|=128,256, d=2048..3072),
running full SVD on W_vocab wastes gigabytes of VRAM on the |V| x |V| left matrix U.
Instead, we accumulate the d x d Gram matrix G = W_vocab^T @ W_vocab in vocabulary chunks
and solve symmetric eigendecomposition G = V @ diag(sigma^2) @ V^T in float32 (<35 MB VRAM).
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class SpectralBasis:
    singular_values: np.ndarray   # [d] descending sigma_1 >= ... >= sigma_d
    right_vectors: np.ndarray     # [d, d] columns v_1 ... v_d
    cutoff_r: int                 # Principal semantic rank r
    effective_rank: float         # Roy & Vetterli spectral entropy effective rank
    captured_energy_ratio: float  # sum_{i<=r} sigma_i^2 / sum_all sigma_i^2

    @property
    def v_parallel(self) -> np.ndarray:
        """Principal monitored basis V_{1:r} of shape [d, r]."""
        return self.right_vectors[:, : self.cutoff_r]

    @property
    def v_perp(self) -> np.ndarray:
        """Trailing metameric basis V_{r+1:d} of shape [d, d - r]."""
        return self.right_vectors[:, self.cutoff_r :]

    @property
    def sigma_tail_max(self) -> float:
        """Largest singular value in the unmonitored tail: sigma_{r+1}."""
        if self.cutoff_r >= len(self.singular_values):
            return 0.0
        return float(self.singular_values[self.cutoff_r])


def compute_gram_svd_numpy(
    w_vocab: np.ndarray,
    cutoff_r: int,
    chunk_size: int = 16384,
) -> SpectralBasis:
    """Chunked exact right-singular decomposition in float64 NumPy."""
    v_size, d = w_vocab.shape
    gram = np.zeros((d, d), dtype=np.float64)
    for start in range(0, v_size, chunk_size):
        chunk = w_vocab[start : start + chunk_size].astype(np.float64)
        gram += chunk.T @ chunk

    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    sigmas = np.sqrt(eigvals)

    total_e = float(np.sum(eigvals) + 1e-12)
    p = eigvals / total_e
    ent = -float(np.sum(p * np.log(p + 1e-15)))
    erank = math.exp(ent)
    captured = float(np.sum(eigvals[:cutoff_r]) / total_e)

    return SpectralBasis(
        singular_values=sigmas,
        right_vectors=eigvecs,
        cutoff_r=cutoff_r,
        effective_rank=erank,
        captured_energy_ratio=captured,
    )


def compute_gram_svd_torch(
    w_vocab_tensor,
    cutoff_ratio: float = 0.15,
    chunk_size: int = 16384,
):
    """
    Chunked exact right-singular decomposition on GPU/CPU PyTorch tensor [|V|, d].
    Returns (V_parallel [d, r], sigmas [d], SpectralBasis).
    """
    import torch

    v_size, d = w_vocab_tensor.shape
    cutoff_r = max(1, min(d - 1, int(round(d * cutoff_ratio))))
    device = w_vocab_tensor.device
    gram = torch.zeros((d, d), dtype=torch.float32, device=device)

    with torch.no_grad():
        for start in range(0, v_size, chunk_size):
            chunk = w_vocab_tensor[start : start + chunk_size].to(torch.float32)
            gram.addmm_(chunk.T, chunk)

        eigvals, eigvecs = torch.linalg.eigh(gram)
        eigvals = torch.clamp(eigvals.flip(0), min=0.0)
        eigvecs = eigvecs.flip(1)
        sigmas = torch.sqrt(eigvals)

    sig_np = sigmas.detach().cpu().numpy()
    vec_np = eigvecs.detach().cpu().numpy()
    ev_np = eigvals.detach().cpu().numpy()
    total_e = float(np.sum(ev_np) + 1e-12)
    p = ev_np / total_e
    erank = math.exp(-float(np.sum(p * np.log(p + 1e-15))))

    basis = SpectralBasis(
        singular_values=sig_np,
        right_vectors=vec_np,
        cutoff_r=cutoff_r,
        effective_rank=erank,
        captured_energy_ratio=float(np.sum(ev_np[:cutoff_r]) / total_e),
    )
    v_par = eigvecs[:, :cutoff_r].to(w_vocab_tensor.dtype)
    return v_par, sigmas, basis


def theorem1_kl_upper_bound(sigma_r_plus_1: float, power_budget_p: float) -> float:
    """
    Theorem 1(a): D_KL(Softmax(W h) || Softmax(W(h + delta))) <= 0.5 * sigma_{r+1}^2 * P
    Derived from the spectral norm bound of the LogSumExp Hessian:
    0 <= nabla^2 log Z(l) = diag(p) - p p^T <= 0.5 * I (actually <= I in L2; <= 0.5 * ||delta_l||^2).
    """
    return 0.5 * (sigma_r_plus_1 ** 2) * power_budget_p


def theorem1_safe_power_for_token_invariance(logit_margin: float, sigma_r_plus_1: float) -> float:
    """
    Theorem 1(b): Greedy argmax token is strictly invariant whenever
    sqrt(P) < logit_margin / (2 * sigma_{r+1}). Returns maximum guaranteed P.
    """
    if sigma_r_plus_1 <= 1e-12:
        return float("inf")
    return (logit_margin / (2.0 * sigma_r_plus_1)) ** 2


def theorem2_covert_capacity_bound(
    d_perp: int,
    power_budget_p: float,
    gamma: float,
    sigma_def: float,
) -> float:
    """
    Theorem 2(b): Upper bound on covert Shannon capacity (bits / Neuralese vector)
    under SSPJ defense D_{gamma, sigma}(h) = P_|| h + gamma P_perp h + sigma_def P_perp xi.
    """
    if d_perp <= 0 or gamma <= 0.0 or power_budget_p <= 0.0:
        return 0.0
    snr = (gamma ** 2) * power_budget_p / (d_perp * (sigma_def ** 2) + 1e-15)
    return 0.5 * d_perp * math.log2(1.0 + snr)
