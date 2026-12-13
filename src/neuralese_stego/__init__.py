"""
Neuralese Steganography & Spectral-Subspace Projection/Jamming (SSPJ) v0.2.0.

Includes:
  - Theorems 1-3: Logit-Metamer Invariance, SSPJ Capacity Collapse & Subspace Pincer
  - Theorem 4 (v0.2.0): Multi-Layer KV-Cache Jacobian Gram-Reuse & LayerSSPJ
  - Entropy-Adaptive Spectral Rank Gate `AdaptiveSSPJ(r_t)`
"""

from .kv_cache_stego import (
    precompute_all_layer_kv_bases,
    apply_layerwise_kv_sspj,
    run_multilayer_kv_stego_benchmark,
)
from .adaptive_rank_sspj import EntropyAdaptiveSSPJ, run_adaptive_rank_benchmark

__version__ = "0.2.0"
