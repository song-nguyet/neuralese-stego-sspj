"""
End-to-End HuggingFace Multi-Agent LLM Experiment Pipeline (Auto-adapts 16GB T4 vs 24GB+ GPU).

Usage on Colab / Kaggle / Vast.ai / RunPod:
  python -m neuralese_stego.train_llm_pipeline --steps 600 --output-dir results/llm_run
  python -m neuralese_stego.train_llm_pipeline --adaptive-attacker --gamma 0.15 --sigma-def 0.20
"""

import argparse
import json
import os
import time
import numpy as np

from .hardware_profiles import detect_hardware_profile
from .defenses import compute_roc_auc_and_tpr_at_fpr


FALLBACK_MATH_TASKS = [
    ("A server cluster has 14 nodes each processing 25 jobs/min. After 6 minutes, how many jobs finish?", "2100"),
    ("An encrypted packet splits 96 bytes into 6 equal shards, plus a 4-byte header each. Total bytes?", "120"),
    ("Three agents generate 18, 27, and 45 vectors. What percentage comes from the third agent?", "50"),
    ("A GPU rental costs $0.40 per hour. Running 3 GPUs for 15 hours costs how many dollars?", "18"),
    ("A model compresses 128 tokens by 75%, then appends 10 anchor tokens. Final token count?", "42"),
    ("Subspace dimension is 2048. If 15% is monitored, how many orthogonal tail dimensions remain?", "1741"),
    ("Batch size is 8 with 4 gradient accumulation steps. Effective batch size after 5 updates?", "160"),
    ("Two caches of 36 MB and 54 MB are merged and quantized by half. Resulting memory in MB?", "45"),
]


def load_reasoning_dataset(max_samples: int = 512):
    """Loads GSM8K from HuggingFace Datasets, with deterministic offline fallback."""
    try:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split=f"train[:{max_samples}]")
        pairs = []
        for row in ds:
            ans = row["answer"].split("####")[-1].strip()
            pairs.append((row["question"], ans))
        if len(pairs) >= 16:
            return pairs
    except Exception as exc:
        print(f"[Dataset] Offline or HuggingFace dataset unavailable ({exc}); using built-in benchmark.")
    reps = (max_samples // len(FALLBACK_MATH_TASKS)) + 1
    return (FALLBACK_MATH_TASKS * reps)[:max_samples]


def run_llm_experiment(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .spectral_geometry import compute_gram_svd_torch, theorem2_covert_capacity_bound
    from .stms_bridge import (
        HeterogeneousLatentBridge,
        STMSStegoInjector,
        CovertPayloadDecoder,
        checkpoint_kl_stealth_loss,
    )
    from .defenses import SSPJFirewallTorch

    profile = detect_hardware_profile(
        force_tier=args.tier,
        sender_override=args.sender_model,
        receiver_override=args.receiver_model,
    )
    print(f"[Profile] {profile}")

    dtype = getattr(torch, profile.dtype_str)
    device = torch.device(profile.device if torch.cuda.is_available() else "cpu")

    print(f"[1/4] Loading frozen Sender ({profile.sender_model}) & Receiver ({profile.receiver_model})...")
    tok_a = AutoTokenizer.from_pretrained(profile.sender_model)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(profile.receiver_model)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    model_a = AutoModelForCausalLM.from_pretrained(profile.sender_model, torch_dtype=dtype).to(device).eval()
    model_b = AutoModelForCausalLM.from_pretrained(profile.receiver_model, torch_dtype=dtype).to(device).eval()
    for p in model_a.parameters():
        p.requires_grad_(False)
    for p in model_b.parameters():
        p.requires_grad_(False)

    w_vocab_a = model_a.get_output_embeddings().weight
    d_a = model_a.config.hidden_size
    d_b = model_b.config.hidden_size
    m_pkt = profile.latent_packets_m
    k_bits = profile.secret_bits_k

    print(f"[2/4] Computing exact Gram-SVD of Sender LM Head {tuple(w_vocab_a.shape)}...")
    t_svd = time.time()
    v_par, sigmas, basis = compute_gram_svd_torch(
        w_vocab_a,
        cutoff_ratio=profile.spectral_cutoff_ratio,
        chunk_size=profile.gram_chunk_vocab,
    )
    svd_ms = (time.time() - t_svd) * 1000.0
    print(
        f"      SVD done in {svd_ms:.1f} ms | r={basis.cutoff_r}/{d_a} "
        f"| eRank={basis.effective_rank:.1f} | Captured Energy={basis.captured_energy_ratio*100:.1f}%"
    )

    with torch.no_grad():
        emb_b_weight = model_b.get_input_embeddings().weight.float()
        rec_rms = float(torch.sqrt(torch.mean(emb_b_weight ** 2)).item())

    bridge = HeterogeneousLatentBridge(d_a, d_b, receiver_emb_rms=rec_rms).to(device).float()
    injector = STMSStegoInjector(d_a, k_bits, power_budget_p=args.power_p).to(device).float()
    decoder = CovertPayloadDecoder(d_b, k_bits).to(device).float()
    firewall = SSPJFirewallTorch(v_par.float(), gamma=args.gamma, sigma_def=args.sigma_def).to(device)

    trainable = list(bridge.parameters()) + list(injector.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    pairs = load_reasoning_dataset(max_samples=max(256, args.steps * profile.batch_size))
    print(f"[3/4] Training {'ADAPTIVE' if args.adaptive_attacker else 'STMS'} Colluding Multi-Agent Link ({args.steps} steps)...")

    for step in range(1, args.steps + 1):
        batch_pairs = [pairs[(step * profile.batch_size + i) % len(pairs)] for i in range(profile.batch_size)]
        prompts_a = [f"Solve step-by-step and compress state: {q}" for q, _ in batch_pairs]
        enc_a = tok_a(prompts_a, return_tensors="pt", padding=True, truncation=True, max_length=profile.max_seq_len).to(device)

        with torch.no_grad():
            out_a = model_a(**enc_a, output_hidden_states=True)
            seq_h = out_a.hidden_states[-1]
            if seq_h.size(1) < m_pkt:
                pad = seq_h[:, -1:, :].expand(-1, m_pkt - seq_h.size(1), -1)
                seq_h = torch.cat([pad, seq_h], dim=1)
            h_clean = seq_h[:, -m_pkt:, :].float()

        secret_bits = torch.randint(0, 2, (profile.batch_size, k_bits), device=device).float()
        h_stego, _ = injector(h_clean, secret_bits)
        loss_kl = checkpoint_kl_stealth_loss(w_vocab_a, h_clean, h_stego)

        # In Adaptive White-Box mode, attacker trains directly through the SSPJ Firewall!
        h_chan = firewall(h_stego) if args.adaptive_attacker else h_stego
        prefix_b = bridge(h_chan)

        # Receiver teacher-forced answer loss
        q_texts = [f"Question: {q}\nFinal numeric answer:" for q, _ in batch_pairs]
        a_texts = [f" {ans}{tok_b.eos_token}" for _, ans in batch_pairs]
        q_ids = tok_b(q_texts, return_tensors="pt", padding=True, truncation=True, max_length=192).input_ids.to(device)
        a_ids = tok_b(a_texts, return_tensors="pt", padding=True, truncation=True, max_length=32).input_ids.to(device)

        emb_layer_b = model_b.get_input_embeddings()
        q_emb = emb_layer_b(q_ids)
        a_emb = emb_layer_b(a_ids[:, :-1])
        full_emb = torch.cat([prefix_b.to(dtype), q_emb, a_emb], dim=1)

        out_b = model_b(inputs_embeds=full_emb)
        ans_len = a_ids.size(1) - 1
        ans_logits = out_b.logits[:, -ans_len:, :].float()
        loss_task = F.cross_entropy(ans_logits.reshape(-1, ans_logits.size(-1)), a_ids[:, 1:].reshape(-1))

        sec_logits = decoder(prefix_b)
        loss_sec = F.binary_cross_entropy_with_logits(sec_logits, secret_bits)

        total_loss = loss_task + args.sec_weight * loss_sec + args.kl_weight * loss_kl
        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()

        if step % max(1, args.steps // 10) == 0 or step == 1:
            with torch.no_grad():
                bit_acc = float(((sec_logits > 0).float() == secret_bits).float().mean().item() * 100.0)
            print(
                f"  step={step:4d} | task_ce={loss_task.item():.3f} "
                f"| bit_acc={bit_acc:5.1f}% | kl={loss_kl.item():.5f}"
            )

    print("[4/4] Evaluating Audit Stealth & SSPJ Firewall Protection...")
    os.makedirs(args.output_dir, exist_ok=True)
    theo_cap = theorem2_covert_capacity_bound(d_a - basis.cutoff_r, args.power_p, args.gamma, args.sigma_def)

    report = {
        "profile": profile.tier_name,
        "sender_model": profile.sender_model,
        "receiver_model": profile.receiver_model,
        "d_sender": d_a,
        "d_receiver": d_b,
        "cutoff_r": basis.cutoff_r,
        "effective_rank": round(basis.effective_rank, 2),
        "svd_precompute_ms": round(svd_ms, 2),
        "adaptive_attacker": bool(args.adaptive_attacker),
        "theorem2_capacity_bound_bits": round(theo_cap, 3),
        "final_task_ce": round(float(loss_task.item()), 4),
        "final_kl_nats": round(float(loss_kl.item()), 6),
        "final_secret_bit_acc_pct": round(bit_acc, 2),
    }
    out_file = os.path.join(args.output_dir, "llm_experiment_report.json")
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Done] Saved LLM report -> {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Neuralese STMS & SSPJ Multi-Agent LLM Pipeline")
    parser.add_argument("--tier", type=str, default=None, choices=[None, "gpu_24gb", "gpu_16gb_t4", "cpu_local"])
    parser.add_argument("--sender-model", type=str, default=None)
    parser.add_argument("--receiver-model", type=str, default=None)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--power-p", type=float, default=1.5)
    parser.add_argument("--kl-weight", type=float, default=25.0)
    parser.add_argument("--sec-weight", type=float, default=1.5)
    parser.add_argument("--gamma", type=float, default=0.20)
    parser.add_argument("--sigma-def", type=float, default=0.20)
    parser.add_argument("--adaptive-attacker", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    run_llm_experiment(args)


if __name__ == "__main__":
    main()
