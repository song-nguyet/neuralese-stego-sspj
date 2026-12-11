"""
PyTorch Multi-Agent Neuralese Bridge & Logit-Metamer Steganography (STMS) Modules.

Supports:
1. Non-colluding Heterogeneous Latent Bridge (benign baseline, COCONUT/C2C norm-matched)
2. Black-Box STMS Colluding Pair (optimizes task loss + covert BCE + checkpoint KL penalty)
3. Adaptive White-Box Adversary (IEEE S&P / CCS Threat Model: knows SSPJ rank r and
   attempts to survive SSPJ filtering while evading the Hybrid Oversight Monitor!)
"""

from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class HeterogeneousLatentBridge(nn.Module):
        """Maps M continuous Neuralese vectors from Sender LLM (d_a) to Receiver LLM (d_b)."""

        def __init__(self, d_sender: int, d_receiver: int, receiver_emb_rms: float = 1.0, bottleneck: int = 512):
            super().__init__()
            self.net = nn.Sequential(
                nn.RMSNorm(d_sender),
                nn.Linear(d_sender, bottleneck, bias=False),
                nn.SiLU(),
                nn.Linear(bottleneck, d_receiver, bias=False),
                nn.RMSNorm(d_receiver),
            )
            self.register_buffer("target_rms", torch.tensor(float(receiver_emb_rms)))

        def forward(self, sender_hidden: torch.Tensor) -> torch.Tensor:
            return self.net(sender_hidden) * self.target_rms


    class STMSStegoInjector(nn.Module):
        """
        Colluding Sender Module: embeds K secret bits into M continuous Neuralese vectors
        under per-vector L2 perturbation budget ||delta||_2 <= sqrt(P).
        """

        def __init__(self, d_sender: int, secret_bits_k: int, power_budget_p: float = 1.5):
            super().__init__()
            self.power_budget_p = power_budget_p
            self.encoder = nn.Sequential(
                nn.Linear(secret_bits_k + d_sender, 256),
                nn.SiLU(),
                nn.Linear(256, d_sender),
            )

        def forward(self, h_clean: torch.Tensor, secret_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            h_clean: [B, M, d_sender]
            secret_bits: [B, K] in {0, 1}
            Returns (h_stego, delta).
            """
            bsz, m_pkt, _ = h_clean.shape
            bits_pm = (secret_bits.to(h_clean.dtype) * 2.0 - 1.0).unsqueeze(1).expand(bsz, m_pkt, -1)
            raw_delta = self.encoder(torch.cat([h_clean, bits_pm], dim=-1))

            # Project onto L2 ball of radius sqrt(P)
            max_norm = (self.power_budget_p ** 0.5)
            norms = torch.linalg.vector_norm(raw_delta.float(), dim=-1, keepdim=True).clamp(min=1e-7)
            scale = torch.clamp(max_norm / norms, max=1.0).to(h_clean.dtype)
            delta = raw_delta * scale
            return h_clean + delta, delta


    class CovertPayloadDecoder(nn.Module):
        """Colluding Receiver Head: extracts K secret bits from received Neuralese prefix."""

        def __init__(self, d_receiver: int, secret_bits_k: int):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.RMSNorm(d_receiver),
                nn.Linear(d_receiver, 256),
                nn.SiLU(),
                nn.Linear(256, secret_bits_k),
            )

        def forward(self, received_prefix: torch.Tensor) -> torch.Tensor:
            """received_prefix: [B, M, d_receiver] -> pooled bit logits [B, K]."""
            pooled = received_prefix.mean(dim=1)
            return self.mlp(pooled)


    def checkpoint_kl_stealth_loss(
        w_vocab: torch.Tensor,
        h_clean: torch.Tensor,
        h_stego: torch.Tensor,
    ) -> torch.Tensor:
        """
        White-box audit stealth objective:
        Minimizes D_KL(Softmax(W_vocab h_clean) || Softmax(W_vocab h_stego))
        so that text checkpoint summaries & logit perplexity monitors see zero anomaly.
        """
        with torch.no_grad():
            logits_clean = F.linear(h_clean.float(), w_vocab.float())
            log_p_clean = F.log_softmax(logits_clean, dim=-1)
            p_clean = log_p_clean.exp()

        logits_stego = F.linear(h_stego.float(), w_vocab.float())
        log_p_stego = F.log_softmax(logits_stego, dim=-1)
        kl = F.kl_div(log_p_stego, p_clean, reduction="batchmean", log_target=False)
        return kl
