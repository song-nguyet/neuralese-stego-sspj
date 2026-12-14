"""
Neuralese Steganography & Spectral-Subspace Projection/Jamming (SSPJ) v1.0.0.

Includes:
  - Theorems 1-3: Logit-Metamer Invariance, SSPJ Capacity Collapse & Subspace Pincer
  - Theorem 4: Multi-Layer KV-Cache Jacobian Gram-Reuse & LayerSSPJ
  - Entropy-Adaptive Spectral Rank Gate `AdaptiveSSPJ(r_t)`
  - Real Pretrained Open-Weight LLM Safetensors Verification (`SmolLM2-135M` BF16 Range Engine)
"""

from .kv_cache_stego import (
    precompute_all_layer_kv_bases,
    apply_layerwise_kv_sspj,
    run_multilayer_kv_stego_benchmark,
)
from .adaptive_rank_sspj import EntropyAdaptiveSSPJ, run_adaptive_rank_benchmark
from .real_llm_safetensors import (
    bf16_bytes_to_fp32,
    evaluate_on_weights,
    run_offline_mini_llama_smoke_test,
    run_real_smollm2_benchmark,
)

from .cross_family_qwen_smollm import (
    evaluate_cross_family_bridge,
    run_offline_cross_family_smoke_test,
    run_real_qwen25_to_smollm2_benchmark,
)

__version__ = "2.0.0"
