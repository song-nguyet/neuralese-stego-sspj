"""
Oversight Monitors & Latent Channel Defenses (NumPy + PyTorch).

Includes:
  - SSPJFirewall (Ours): O(d * r) Spectral-Subspace Projection & Calibrated Jamming
  - IsotropicGaussianDefense (Baseline 1)
  - IntQuantizationDefense (Baseline 2: int8 / int4 bottleneck)
  - Security Metrics: ROC-AUC and TPR @ 1% FPR (mandatory for IEEE S&P / ACM CCS)
"""

import numpy as np


def compute_roc_auc_and_tpr_at_fpr(pos_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float = 0.01):
    """
    Computes exact ROC-AUC and True Positive Rate at a strict False Positive Rate
    (default 1% FPR — standard operational security requirement in IEEE S&P / CCS).
    """
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()

    # Exact Mann-Whitney U ROC-AUC via sorted searchsorted O((N+M) log N)
    neg_sorted = np.sort(neg)
    less = np.searchsorted(neg_sorted, pos, side="left")
    leq = np.searchsorted(neg_sorted, pos, side="right")
    auc = float(np.mean(less + 0.5 * (leq - less)) / max(1, len(neg_sorted)))

    # Threshold at (1 - target_fpr) quantile of clean negative scores
    thresh = float(np.quantile(neg_sorted, 1.0 - target_fpr))
    tpr_at_fpr = float(np.mean(pos > thresh))
    return auc, tpr_at_fpr


class SSPJFirewallNumpy:
    """
    Spectral-Subspace Projection & Calibrated Jamming (SSPJ) in O(d * r) operations.
    D(h) = P_|| h + gamma * P_perp h + sigma_def * P_perp xi
    where P_|| h = (h @ V_par) @ V_par.T avoids storing a d x d matrix.
    """

    def __init__(self, v_parallel: np.ndarray, gamma: float = 0.2, sigma_def: float = 0.2):
        self.v_par = np.asarray(v_parallel, dtype=np.float64)  # [d, r]
        self.gamma = float(gamma)
        self.sigma_def = float(sigma_def)

    def __call__(self, h: np.ndarray, rng: np.random.Generator = None) -> np.ndarray:
        gen = rng if rng is not None else np.random.default_rng()
        h_par = (h @ self.v_par) @ self.v_par.T
        h_perp = h - h_par
        if self.sigma_def > 0.0:
            xi = gen.standard_normal(size=h.shape)
            xi_perp = xi - (xi @ self.v_par) @ self.v_par.T
            noise = self.sigma_def * xi_perp
        else:
            noise = 0.0
        return h_par + self.gamma * h_perp + noise


def quantization_defense_numpy(h: np.ndarray, bits: int = 4) -> np.ndarray:
    """Symmetric uniform activation quantization baseline (e.g. int8 / int4 bottleneck)."""
    qmax = (2 ** (bits - 1)) - 1
    max_abs = np.max(np.abs(h), axis=-1, keepdims=True) + 1e-8
    scale = max_abs / qmax
    q = np.clip(np.round(h / scale), -qmax, qmax)
    return q * scale


try:
    import torch
    import torch.nn as nn

    class SSPJFirewallTorch(nn.Module):
        """O(d * r) GPU-accelerated SSPJ Firewall for HuggingFace LLM hidden states."""

        def __init__(self, v_parallel: torch.Tensor, gamma: float = 0.2, sigma_def: float = 0.2):
            super().__init__()
            self.register_buffer("v_par", v_parallel)  # [d, r]
            self.gamma = gamma
            self.sigma_def = sigma_def

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            h_par = torch.matmul(torch.matmul(h, self.v_par), self.v_par.transpose(0, 1))
            h_perp = h - h_par
            if self.sigma_def > 0.0:
                xi = torch.randn_like(h)
                xi_perp = xi - torch.matmul(torch.matmul(xi, self.v_par), self.v_par.transpose(0, 1))
                return h_par + self.gamma * h_perp + self.sigma_def * xi_perp
            return h_par + self.gamma * h_perp

except ImportError:
    pass
