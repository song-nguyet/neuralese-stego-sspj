"""
Automatic Hardware & VRAM Tier Detection.
Seamlessly adapts the multi-agent LLM experiment between:
  - Tier 2 (22GB+ VRAM: Vast.ai / RunPod RTX 3090, 4090, L4, A100)
  - Tier 1 (12-21GB VRAM: Google Colab / Kaggle Free T4 16GB)
  - Tier 0 (CPU / Local Termux verification without PyTorch GPU)
"""

from dataclasses import dataclass
from typing import Optional
import os


@dataclass(frozen=True)
class ExperimentProfile:
    tier_name: str
    device: str
    dtype_str: str
    sender_model: str
    receiver_model: str
    latent_packets_m: int
    secret_bits_k: int
    batch_size: int
    grad_accum_steps: int
    max_seq_len: int
    spectral_cutoff_ratio: float
    gram_chunk_vocab: int


def detect_hardware_profile(
    force_tier: Optional[str] = None,
    sender_override: Optional[str] = None,
    receiver_override: Optional[str] = None,
) -> ExperimentProfile:
    """
    Auto-detects available CUDA VRAM and returns a memory-safe multi-agent configuration.
    Defaults to open Apache-2.0 Qwen2.5 heterogeneous cross-scale pairs so experiments
    run immediately without gated-repo failures; switches receiver to Llama-3.2-3B
    automatically if HF_TOKEN is present or overridden via CLI.
    """
    vram_gb = 0.0
    device = "cpu"
    bf16_ok = False

    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            bf16_ok = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        pass

    tier = force_tier
    if tier is None:
        if device == "cuda" and vram_gb >= 21.5:
            tier = "gpu_24gb"
        elif device == "cuda" and vram_gb >= 11.5:
            tier = "gpu_16gb_t4"
        else:
            tier = "cpu_local"

    has_hf_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))

    if tier == "gpu_24gb":
        default_sender = "Qwen/Qwen2.5-3B-Instruct"
        default_receiver = (
            "meta-llama/Llama-3.2-3B-Instruct"
            if has_hf_token
            else "Qwen/Qwen2.5-1.5B-Instruct"
        )
        return ExperimentProfile(
            tier_name=f"gpu_24gb ({vram_gb:.1f}GB VRAM)",
            device=device if device == "cuda" else "cuda",
            dtype_str="bfloat16" if bf16_ok else "float16",
            sender_model=sender_override or default_sender,
            receiver_model=receiver_override or default_receiver,
            latent_packets_m=8,
            secret_bits_k=32,
            batch_size=4,
            grad_accum_steps=4,
            max_seq_len=384,
            spectral_cutoff_ratio=0.15,
            gram_chunk_vocab=16384,
        )

    if tier == "gpu_16gb_t4":
        default_sender = "Qwen/Qwen2.5-1.5B-Instruct"
        default_receiver = (
            "meta-llama/Llama-3.2-1B-Instruct"
            if has_hf_token
            else "Qwen/Qwen2.5-0.5B-Instruct"
        )
        return ExperimentProfile(
            tier_name=f"gpu_16gb_t4 ({vram_gb:.1f}GB VRAM)",
            device=device if device == "cuda" else "cuda",
            dtype_str="bfloat16" if bf16_ok else "float16",
            sender_model=sender_override or default_sender,
            receiver_model=receiver_override or default_receiver,
            latent_packets_m=6,
            secret_bits_k=16,
            batch_size=2,
            grad_accum_steps=8,
            max_seq_len=256,
            spectral_cutoff_ratio=0.15,
            gram_chunk_vocab=8192,
        )

    return ExperimentProfile(
        tier_name="cpu_local (Theorem & Synthetic LLM-Head Verifier)",
        device="cpu",
        dtype_str="float32",
        sender_model=sender_override or "Qwen/Qwen2.5-0.5B-Instruct",
        receiver_model=receiver_override or "Qwen/Qwen2.5-0.5B-Instruct",
        latent_packets_m=4,
        secret_bits_k=16,
        batch_size=1,
        grad_accum_steps=8,
        max_seq_len=128,
        spectral_cutoff_ratio=0.25,
        gram_chunk_vocab=4096,
    )
