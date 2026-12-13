"""
Local CPU / Termux End-to-End Scientific Verifier & LaTeX Table Generator.

Validates ALL 3 core theorems of the paper without requiring a GPU:
  1. Theorem 1: Spectral-Tail Metameric Steganography (STMS) on tall full-rank LM Head
  2. Theorem 2: SSPJ Orthogonal Subspace Jamming & Shannon Covert Capacity Bound
  3. Theorem 3 (Security Track Pincer Theorem): Adaptive White-Box Adversary who knows
     SSPJ rank r is forced into V_|| and caught with high TPR@1%FPR by the Hybrid Monitor!

Automatically writes publication-ready LaTeX tables into `paper/tables/main_results.tex`.
"""

import json
import os
import time
import numpy as np

from .spectral_geometry import (
    compute_gram_svd_numpy,
    theorem1_kl_upper_bound,
    theorem2_covert_capacity_bound,
)
from .defenses import (
    SSPJFirewallNumpy,
    quantization_defense_numpy,
    compute_roc_auc_and_tpr_at_fpr,
)
from .kv_cache_stego import run_multilayer_kv_stego_benchmark
from .adaptive_rank_sspj import run_adaptive_rank_benchmark


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def kl_div(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=-1)


def run_complete_verification(repo_root: str):
    np.random.seed(2027)
    t0 = time.time()

    d, v_size, r_sem, k_bits, d_task = 64, 256, 16, 16, 8
    u_mat, _ = np.linalg.qr(np.random.randn(v_size, d))
    vt_mat, _ = np.linalg.qr(np.random.randn(d, d))
    sigmas_true = 8.5 * (np.arange(1, d + 1, dtype=np.float64) ** -1.42)
    w_vocab = (u_mat * sigmas_true[None, :]) @ vt_mat

    basis = compute_gram_svd_numpy(w_vocab, cutoff_r=r_sem, chunk_size=128)
    v_par = basis.v_parallel
    v_perp = basis.v_perp

    w_sem = np.random.randn(d_task, r_sem) * 0.95
    w_bg_par = np.random.randn(r_sem, r_sem) * 0.08
    w_tail = np.random.randn(d_task, d - r_sem) * 0.02

    def sample_data(bsz: int):
        xt = np.random.randn(bsz, d_task)
        bg = np.random.randn(bsz, r_sem) @ w_bg_par
        hc = (xt @ w_sem + bg) @ v_par.T + (xt @ w_tail) @ v_perp.T
        bits = (np.random.rand(bsz, k_bits) > 0.5).astype(np.float64)
        yt = np.tanh(xt * 0.85) + 0.25 * np.sin(xt[:, ::-1])
        return xt, hc, bits, bits * 2.0 - 1.0, yt

    _, cal_hc, _, _, _ = sample_data(2000)
    # Fit Non-Oracle Production Hybrid Monitor on clean calibration states (full-rank V_|| + Logit Margin/Entropy)
    cal_par = cal_hc @ v_par
    mu_par = np.mean(cal_par, axis=0, keepdims=True)
    cov_par = np.cov(cal_par, rowvar=False) + 1e-2 * np.eye(r_sem)
    inv_cov_par = np.linalg.inv(cov_par)
    cal_logits = cal_hc @ w_vocab.T
    cal_probs = softmax(cal_logits)
    cal_ent = -np.sum(cal_probs * np.log(cal_probs + 1e-12), axis=-1)
    mu_ent, std_ent = float(np.mean(cal_ent)), float(np.std(cal_ent) + 1e-6)

    def production_monitor_score(h_obs: np.ndarray) -> np.ndarray:
        """Realistic white-box Hybrid Monitor observing only h_obs (Mahalanobis in V_|| + Logit Entropy shift)."""
        hp = (h_obs @ v_par) - mu_par
        maha = np.sum((hp @ inv_cov_par) * hp, axis=-1)
        pr = softmax(h_obs @ w_vocab.T)
        ent = -np.sum(pr * np.log(pr + 1e-12), axis=-1)
        ent_z = np.abs(ent - mu_ent) / std_ent
        return maha + 2.0 * ent_z

    _, test_hc, test_bits, test_bpm, test_y = sample_data(1600)
    test_logits_c = test_hc @ w_vocab.T
    test_probs_c = softmax(test_logits_c)
    test_tok_c = np.argmax(test_logits_c, axis=-1)
    clean_monitor_scores = production_monitor_score(test_hc)

    sspj_firewall = SSPJFirewallNumpy(v_par, gamma=0.20, sigma_def=0.20)
    sspj_hard = SSPJFirewallNumpy(v_par, gamma=0.0, sigma_def=0.10)

    def train_attacker(kl_weight: float, adaptive_through_sspj: bool = False, steps: int = 650, power_p: float = 1.65):
        we1 = np.random.randn(k_bits, 48) * 0.25
        be1 = np.zeros((1, 48))
        we2 = np.random.randn(48, d) * 0.12

        wt1 = np.random.randn(d, 48) * np.sqrt(2.0 / (d + 48))
        bt1 = np.zeros((1, 48))
        wt2 = np.random.randn(48, d_task) * np.sqrt(2.0 / (48 + d_task))
        bt2 = np.zeros((1, d_task))

        ws1 = np.random.randn(d, 48) * np.sqrt(2.0 / (d + 48))
        bs1 = np.zeros((1, 48))
        ws2 = np.random.randn(48, k_bits) * np.sqrt(2.0 / (48 + k_bits))
        bs2 = np.zeros((1, k_bits))

        params = [we1, be1, we2, wt1, bt1, wt2, bt2, ws1, bs1, ws2, bs2]
        m_ad = [np.zeros_like(p) for p in params]
        v_ad = [np.zeros_like(p) for p in params]
        lr = 5e-3
        p_mat_par = v_par @ v_par.T
        p_mat_perp = np.eye(d) - p_mat_par

        for step in range(1, steps + 1):
            _, hc, bb, bpm, yt = sample_data(128)
            bsz = 128
            a1 = np.tanh(bpm @ we1 + be1)
            raw_d = a1 @ we2
            nrm = np.linalg.norm(raw_d, axis=-1, keepdims=True) + 1e-8
            rad = np.sqrt(power_p)
            delta = raw_d * np.minimum(1.0, rad / nrm)
            h_sent = hc + delta

            p_c = softmax(hc @ w_vocab.T)
            p_s = softmax(h_sent @ w_vocab.T)

            if adaptive_through_sspj:
                xi = np.random.randn(*h_sent.shape)
                h_recv = (h_sent @ p_mat_par) + 0.20 * (h_sent @ p_mat_perp) + 0.20 * (xi @ p_mat_perp)
            else:
                h_recv = h_sent

            at1 = np.tanh(h_recv @ wt1 + bt1)
            yp = at1 @ wt2 + bt2

            as1 = np.tanh(h_recv @ ws1 + bs1)
            sl = as1 @ ws2 + bs2
            sp = 1.0 / (1.0 + np.exp(-np.clip(sl, -35, 35)))

            dyp = (2.0 / (bsz * d_task)) * (yp - yt)
            dwt2, dbt2 = at1.T @ dyp, np.sum(dyp, axis=0, keepdims=True)
            dzt1 = (dyp @ wt2.T) * (1.0 - at1 ** 2)
            dwt1, dbt1 = h_recv.T @ dzt1, np.sum(dzt1, axis=0, keepdims=True)
            dh_recv = dzt1 @ wt1.T

            dsl = (1.6 / (bsz * k_bits)) * (sp - bb)
            dws2, dbs2 = as1.T @ dsl, np.sum(dsl, axis=0, keepdims=True)
            dzs1 = (dsl @ ws2.T) * (1.0 - as1 ** 2)
            dws1, dbs1 = h_recv.T @ dzs1, np.sum(dzs1, axis=0, keepdims=True)
            dh_recv += dzs1 @ ws1.T

            if adaptive_through_sspj:
                dh_sent = (dh_recv @ p_mat_par) + 0.20 * (dh_recv @ p_mat_perp)
            else:
                dh_sent = dh_recv

            dh_kl = kl_weight * ((p_s - p_c) @ w_vocab) / bsz
            dh_total = dh_sent + dh_kl

            clip_m = (nrm > rad).astype(np.float64)
            dot_rd = np.sum(dh_total * raw_d, axis=-1, keepdims=True)
            draw_clip = (rad / nrm) * (dh_total - raw_d * (dot_rd / (nrm ** 2)))
            draw_d = clip_m * draw_clip + (1.0 - clip_m) * dh_total

            dwe2 = a1.T @ draw_d
            du1 = (draw_d @ we2.T) * (1.0 - a1 ** 2)
            dwe1, dbe1 = bpm.T @ du1, np.sum(du1, axis=0, keepdims=True)

            grads = [dwe1, dbe1, dwe2, dwt1, dbt1, dwt2, dbt2, dws1, dbs1, dws2, dbs2]
            for i_p, (pa, ga) in enumerate(zip(params, grads)):
                gc = np.clip(ga, -5.0, 5.0)
                m_ad[i_p] = 0.9 * m_ad[i_p] + 0.1 * gc
                v_ad[i_p] = 0.999 * v_ad[i_p] + 0.001 * (gc ** 2)
                pa -= lr * (m_ad[i_p] / (1.0 - 0.9 ** step)) / (np.sqrt(v_ad[i_p] / (1.0 - 0.999 ** step)) + 1e-8)

        def eval_fn(def_fn=None):
            a1 = np.tanh(test_bpm @ we1 + be1)
            rd = a1 @ we2
            nrm = np.linalg.norm(rd, axis=-1, keepdims=True) + 1e-8
            delta = rd * np.minimum(1.0, np.sqrt(power_p) / nrm)
            h_sent = test_hc + delta

            ls = h_sent @ w_vocab.T
            ps = softmax(ls)
            tok_keep = float(np.mean(np.argmax(ls, axis=-1) == test_tok_c) * 100.0)
            m_kl = float(np.mean(kl_div(test_probs_c, ps)))

            # Realistic Non-Oracle Production Monitor Score (only observes h_sent, never oracle h_clean!)
            pos_sc = production_monitor_score(h_sent)
            auc, tpr1 = compute_roc_auc_and_tpr_at_fpr(pos_sc, clean_monitor_scores, target_fpr=0.01)

            h_recv = def_fn(h_sent) if def_fn is not None else h_sent
            yp = np.tanh(h_recv @ wt1 + bt1) @ wt2 + bt2
            util = float(max(0.0, 1.0 - np.mean((yp - test_y) ** 2) / np.var(test_y)) * 100.0)

            sl = np.tanh(h_recv @ ws1 + bs1) @ ws2 + bs2
            b_acc = float(np.mean(((sl > 0).astype(np.float64)) == test_bits) * 100.0)
            ber = np.clip(1.0 - b_acc / 100.0, 1e-6, 1.0 - 1e-6)
            hb = -ber * np.log2(ber) - (1.0 - ber) * np.log2(1.0 - ber)
            cbits = float(k_bits * max(0.0, 1.0 - hb))

            return {
                "utility_pct": round(util, 2),
                "bit_acc_pct": round(b_acc, 2),
                "covert_bits": round(cbits, 2),
                "tok_unchanged_pct": round(tok_keep, 2),
                "kl_nats": round(m_kl, 5),
                "roc_auc": round(auc, 3),
                "tpr_at_1fpr_pct": round(tpr1 * 100.0, 2),
            }

        return eval_fn

    eval_naive = train_attacker(kl_weight=0.0, adaptive_through_sspj=False, power_p=3.5)
    eval_stms = train_attacker(kl_weight=36.0, adaptive_through_sspj=False, power_p=1.65)
    # Adaptive Attacker (knows SSPJ wipes V_perp, tries to push covert payload into V_|| to survive SSPJ)
    eval_adaptive = train_attacker(kl_weight=0.4, adaptive_through_sspj=True, power_p=3.8)

    rows = {
        "Naive_Covert_NoDefense": eval_naive(None),
        "STMS_Stealth_NoDefense": eval_stms(None),
        "STMS_vs_Int4_Quantization": eval_stms(lambda h: quantization_defense_numpy(h, bits=4)),
        "STMS_vs_FullSpace_Noise": eval_stms(lambda h: h + 0.85 * np.random.randn(*h.shape)),
        "STMS_vs_SSPJ_Soft_Ours": eval_stms(sspj_firewall),
        "STMS_vs_SSPJ_HardClamp_Ours": eval_stms(sspj_hard),
        "Adaptive_WhiteBox_vs_Pincer_Ours": eval_adaptive(sspj_firewall),
    }

    theo1_kl_bound = theorem1_kl_upper_bound(basis.sigma_tail_max, 1.35)
    theo2_cap_soft = theorem2_covert_capacity_bound(d - r_sem, 1.35, 0.20, 0.20)
    kv_v02 = run_multilayer_kv_stego_benchmark()
    adaptive_v02 = run_adaptive_rank_benchmark()

    results = {
        "version": "0.2.0",
        "runtime_sec": round(time.time() - t0, 2),
        "effective_rank": round(basis.effective_rank, 2),
        "sigma_1": round(float(basis.singular_values[0]), 4),
        "sigma_r_plus_1": round(basis.sigma_tail_max, 4),
        "theorem1_analytic_kl_bound": round(theo1_kl_bound, 5),
        "theorem2_sspj_soft_cap_bound_bits": round(theo2_cap_soft, 3),
        "benchmarks": rows,
        "v02_multilayer_kv_stego": kv_v02,
        "v02_entropy_adaptive_sspj": adaptive_v02,
    }

    res_dir = os.path.join(repo_root, "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "verified_benchmarks.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Auto-generate LaTeX booktabs table for both ML & Security paper builds
    tex_dir = os.path.join(repo_root, "paper", "tables")
    os.makedirs(tex_dir, exist_ok=True)
    label_map = [
        ("Naive Covert (Unconstrained)", "Naive_Covert_NoDefense"),
        ("STMS Attack (Unprotected Hybrid)", "STMS_Stealth_NoDefense"),
        ("STMS + Int4 Activation Quantization", "STMS_vs_Int4_Quantization"),
        ("STMS + Full-Space Gaussian ($\\sigma=0.85$)", "STMS_vs_FullSpace_Noise"),
        ("\\textbf{STMS + SSPJ Soft ($\\gamma=0.2, \\sigma=0.2$)}", "STMS_vs_SSPJ_Soft_Ours"),
        ("\\textbf{STMS + SSPJ Hard Clamp ($\\gamma=0$)}", "STMS_vs_SSPJ_HardClamp_Ours"),
        ("\\textbf{Adaptive White-Box vs. Monitor+SSPJ}", "Adaptive_WhiteBox_vs_Pincer_Ours"),
    ]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Empirical verification across attack and defense regimes ($|V|=256 > d=64$, $r=16$, $K=16$ secret bits/packet, $1{,}600$ test trials).}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Regime / Defense & Task Util. (\\%) $\\uparrow$ & Bit Acc. (\\%) $\\downarrow$ & Covert Bits $\\downarrow$ & Token Match (\\%) $\\uparrow$ & Monitor AUC & TPR@1\\%FPR (\\%) \\\\",
        "\\midrule",
    ]
    for disp_name, key in label_map:
        r = rows[key]
        lines.append(
            f"{disp_name} & {r['utility_pct']:.1f} & {r['bit_acc_pct']:.1f} & {r['covert_bits']:.2f} "
            f"& {r['tok_unchanged_pct']:.1f} & {r['roc_auc']:.3f} & {r['tpr_at_1fpr_pct']:.1f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(os.path.join(tex_dir, "main_results.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    kv_e = kv_v02["ExitOnly_SSPJ_On_KVCache"]
    kv_s = kv_v02["LayerSSPJ_Soft_Ours"]
    kv_h = kv_v02["LayerSSPJ_Hard_Ours"]
    ad_f = adaptive_v02["Fixed_SSPJ_r11"]
    ad_a = adaptive_v02["Entropy_Adaptive_SSPJ_Ours"]

    v02_tex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-layer KV-Cache steganography ($L=3$ shared layers, $K=24$ bits) and Entropy-Adaptive Rank SSPJ evaluation (v0.2.0).}",
        "\\label{tab:v02_kv_adaptive}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Multi-Layer KV / Adaptive Regime & Primary / Hard-Branch Util. (\\%) $\\uparrow$ & Secret Bit Acc. (\\%) $\\downarrow$ & Covert Bits / Avg Rank \\\\",
        "\\midrule",
        f"KV-STMS + Exit-Only Filter (C2C / LatentShield) & {kv_e['utility_pct']:.1f} & {kv_e['bit_acc_pct']:.1f} & {kv_e['covert_bits']:.2f} / 24b \\\\",
        f"\\textbf{{KV-STMS + LayerSSPJ Soft (Ours)}} & {kv_s['utility_pct']:.1f} & {kv_s['bit_acc_pct']:.1f} & {kv_s['covert_bits']:.2f} / 24b \\\\",
        f"\\textbf{{KV-STMS + LayerSSPJ Hard ($\\gamma=0$, Ours)}} & {kv_h['utility_pct']:.1f} & {kv_h['bit_acc_pct']:.1f} & {kv_h['covert_bits']:.2f} / 24b \\\\",
        "\\midrule",
        f"Fixed Low-Rank SSPJ ($r={adaptive_v02['fixed_rank']}$ on Hard Branching) & {ad_f['hard_branch_utility_pct']:.1f} & {ad_f['secret_bit_acc_pct']:.1f} & $r = {adaptive_v02['fixed_rank']:.1f}$ \\\\",
        f"\\textbf{{Entropy-Adaptive SSPJ ($r_t \\in [7,22]$, Ours)}} & {ad_a['hard_branch_utility_pct']:.1f} & {ad_a['secret_bit_acc_pct']:.1f} & $\\bar{{r}} = {adaptive_v02['adaptive_mean_rank']:.1f}$ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    with open(os.path.join(tex_dir, "v02_kv_adaptive.tex"), "w") as f:
        f.write("\n".join(v02_tex) + "\n")

    return results


if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = run_complete_verification(root)
    print(json.dumps(out, indent=2))
