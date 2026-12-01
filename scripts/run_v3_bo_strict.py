"""Verify 5-round closed-loop BO (10 seeds, exact Thakur et al. 2026 protocol) using
the STRICT zero-leakage Proposition 1 screener (Pass-1 threshold tau_1 + Bernoulli Pass 2),
so every section of the v3 manuscript uses one single mathematically airtight algorithm.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_POSTER = ROOT / "artifacts/ml4molecules-poster-v2"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_POSTER))
sys.path.insert(0, str(OUT))

from killtest_phase1 import build_mutation_matrix, fit_predict_hybrid_kernel, load_flip2_embeddings, load_raw_csv
from benchmark_bo_5round import fit_gp_matern52_from_dist, precompute_scaled_dists
from benchmark_mondrian import marginal_conformal_screen
from run_v3_benchmarks import (
    choose_pass1_threshold,
    sample_pass2_bernoulli,
    strict_uniform_pos_screen,
    strict_weighted_pos_screen,
)


def run_strict_bo(name, seqs, y, X_heavy, X_cheap, surr_mode,
                  n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=360,
                  top_pct=0.05, hit_mask_override=None, seeds=tuple(range(1, 11))):
    N = len(y)
    M, _ = build_mutation_matrix(seqs)
    if hit_mask_override is not None:
        top_mask = hit_mask_override.astype(bool)
    else:
        top_mask = y >= float(np.quantile(y, 1.0 - top_pct))
    n_top_total = int(top_mask.sum())

    D_heavy = precompute_scaled_dists(X_heavy)
    below_med = np.flatnonzero(y <= np.median(y))

    policies = ["full_oracle", "random", "direct_swap", "marg_res_cf", "unif_pos_cf", "wt_pos_cf"]
    results = {p: {"cov_by_round": [], "oracle_calls": [], "best_y": []} for p in policies}

    for seed in seeds:
        rng_init = np.random.default_rng(1000 + seed)
        init_ix = rng_init.choice(below_med, size=n_init, replace=False)

        for pol in policies:
            rng = np.random.default_rng(2000 + seed * 31 + policies.index(pol))
            observed = list(init_ix.tolist())
            obs_set = set(observed)
            total_oracle_calls = 0
            cov_traj = []

            for rd in range(n_rounds):
                unobs = np.array([i for i in range(N) if i not in obs_set], dtype=int)
                if len(unobs) <= batch_size:
                    chosen_global = unobs
                elif pol == "random":
                    chosen_global = rng.choice(unobs, size=batch_size, replace=False)
                elif pol == "full_oracle":
                    ucb = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], unobs, beta=1.0)
                    total_oracle_calls += len(unobs)
                    chosen_global = unobs[np.argsort(-ucb)[:batch_size]]
                else:
                    K_eff = min(K_cal_per_round, int(0.35 * len(unobs)))
                    K1 = int(0.50 * K_eff)
                    K2 = K_eff - K1
                    perm = rng.permutation(len(unobs))

                    if pol == "direct_swap":
                        all_q_g = unobs[perm[:K_eff]]
                        rest_g = unobs[perm[K_eff:]]
                        t_q = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], all_q_g, beta=1.0)
                        total_oracle_calls += len(all_q_g)
                        X_q = X_cheap[all_q_g] if X_cheap is not None else None
                        X_r = X_cheap[rest_g] if X_cheap is not None else None
                        s_r = fit_predict_hybrid_kernel(M[all_q_g], X_q, t_q, M[rest_g], X_r, seed=seed * 10 + rd, mode=surr_mode)
                        comb_g = np.concatenate([all_q_g, rest_g])
                        comb_s = np.concatenate([t_q, s_r])
                        chosen_global = comb_g[np.argsort(-comb_s)[:batch_size]]
                    else:
                        fit_g = unobs[perm[:K1]]
                        rem_g = unobs[perm[K1:]]
                        t_fit = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], fit_g, beta=1.0)
                        total_oracle_calls += len(fit_g)
                        X_fit = X_cheap[fit_g] if X_cheap is not None else None
                        X_rem = X_cheap[rem_g] if X_cheap is not None else None
                        s_rem = fit_predict_hybrid_kernel(M[fit_g], X_fit, t_fit, M[rem_g], X_rem, seed=seed * 10 + rd, mode=surr_mode)

                        n_rem = len(rem_g)
                        if pol in ("marg_res_cf", "unif_pos_cf"):
                            cal_rel = rng.choice(n_rem, size=K2, replace=True)
                            cal_uniq = np.unique(cal_rel)
                            mask = np.zeros(n_rem, dtype=bool); mask[cal_uniq] = True
                            ev_rel = np.flatnonzero(~mask)
                            t_cal_uniq = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], rem_g[cal_uniq], beta=1.0)
                            total_oracle_calls += len(cal_uniq)
                            map_u = {int(c): float(v) for c, v in zip(cal_uniq, t_cal_uniq)}
                            t_cal = np.array([map_u[int(c)] for c in cal_rel], dtype=np.float64)
                            if pol == "marg_res_cf":
                                keep_ev = marginal_conformal_screen(s_rem[cal_rel], t_cal, s_rem[ev_rel], batch_size, alpha=0.10)
                            else:
                                tau_1 = choose_pass1_threshold(t_fit, K2, 1.60, 0.10, len(ev_rel), batch_size)
                                keep_ev, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_cal, tau_1, s_rem[ev_rel], batch_size, alpha=0.10)
                            keep_g = rem_g[ev_rel[keep_ev]]
                            t_keep = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], keep_g, beta=1.0)
                            total_oracle_calls += len(keep_g)
                            evald_g = np.concatenate([fit_g, rem_g[cal_uniq], keep_g])
                            evald_t = np.concatenate([t_fit, t_cal_uniq, t_keep])
                            chosen_global = evald_g[np.argsort(-evald_t)[:batch_size]]
                        else:
                            n_hi = max(batch_size + 20, int(0.20 * n_rem))
                            n_hi = min(n_rem - 20, n_hi)
                            order = np.argsort(-s_rem)
                            hi_pool, lo_pool = order[:n_hi], order[n_hi:]
                            cal_rel, w_cal, w_hi, w_lo = sample_pass2_bernoulli(rng, hi_pool, lo_pool, K2, q_hi=0.50)
                            cal_uniq = np.unique(cal_rel)
                            mask = np.zeros(n_rem, dtype=bool); mask[cal_uniq] = True
                            ev_rel = np.flatnonzero(~mask)
                            hi_set = np.zeros(n_rem, dtype=bool); hi_set[hi_pool] = True
                            w_ev = np.where(hi_set[ev_rel], w_hi, w_lo)
                            t_cal_uniq = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], rem_g[cal_uniq], beta=1.0)
                            total_oracle_calls += len(cal_uniq)
                            map_u = {int(c): float(v) for c, v in zip(cal_uniq, t_cal_uniq)}
                            t_cal = np.array([map_u[int(c)] for c in cal_rel], dtype=np.float64)
                            tau_1 = choose_pass1_threshold(t_fit, K2, w_lo, 0.10, len(ev_rel), batch_size)
                            keep_ev, _, _ = strict_weighted_pos_screen(s_rem[cal_rel], t_cal, w_cal, tau_1, s_rem[ev_rel], w_ev, batch_size, alpha=0.10)
                            keep_g = rem_g[ev_rel[keep_ev]]
                            t_keep = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], keep_g, beta=1.0)
                            total_oracle_calls += len(keep_g)
                            evald_g = np.concatenate([fit_g, rem_g[cal_uniq], keep_g])
                            evald_t = np.concatenate([t_fit, t_cal_uniq, t_keep])
                            chosen_global = evald_g[np.argsort(-evald_t)[:batch_size]]

                for g in chosen_global:
                    gi = int(g)
                    if gi not in obs_set:
                        observed.append(gi)
                        obs_set.add(gi)
                acquired = np.array(observed[n_init:], dtype=int)
                cov_traj.append(float(top_mask[acquired].sum() / max(1, n_top_total)))

            results[pol]["cov_by_round"].append(cov_traj)
            results[pol]["oracle_calls"].append(total_oracle_calls)
            results[pol]["best_y"].append(float(np.max(y[observed[n_init:]])))

    full_calls = float(np.mean(results["full_oracle"]["oracle_calls"]))
    out = {"landscape": name, "N": N, "n_top": n_top_total, "batch_size": batch_size, "n_rounds": n_rounds, "policies": {}}
    print(f"\n=== STRICT BO: {name} (N={N}, top={n_top_total}) ===", flush=True)
    for pol in policies:
        arr = np.array(results[pol]["cov_by_round"])
        calls = float(np.mean(results[pol]["oracle_calls"]))
        pct = 100.0 * calls / full_calls
        sp = full_calls / max(1.0, calls) if calls > 0 else float("inf")
        out["policies"][pol] = dict(
            final_cov_mean=float(arr[:, -1].mean()),
            final_cov_sem=float(arr[:, -1].std(ddof=1) / math.sqrt(len(seeds))),
            traj_mean=[float(x) for x in arr.mean(axis=0)],
            traj_sem=[float(x) for x in arr.std(axis=0, ddof=1) / math.sqrt(len(seeds))],
            oracle_calls_mean=calls,
            oracle_calls_pct=pct,
            speedup=sp,
            best_y_mean=float(np.mean(results[pol]["best_y"])),
        )
        print(f"  {pol:12s}: cov={arr[:,-1].mean()*100:5.1f}+/-{arr[:,-1].std(ddof=1)/math.sqrt(len(seeds))*100:4.1f}%  calls={pct:5.1f}%  red={sp:4.2f}x", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    all_bo = []

    raw_u = load_raw_csv("trpb_by_position")
    rids_u, off_u, X_u = load_flip2_embeddings("trpb_by_position", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    va_s, va_e = off_u["validation"]
    all_bo.append(run_strict_bo("TrpB (5k, 650M)", [raw_u[r][0] for r in rids_u[va_s:va_e]],
                                np.array([raw_u[r][1] for r in rids_u[va_s:va_e]]), X_u[va_s:va_e], None, "geno_rbf"))

    raw_a = load_raw_csv("amylase_by_mutation")
    rids_a, off_a, X_a = load_flip2_embeddings("amylase_by_mutation", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    all_bo.append(run_strict_bo("Amylase (3k, 650M)", [raw_a[r][0] for r in rids_a],
                                np.array([raw_a[r][1] for r in rids_a]), X_a, None, "geno_rbf"))

    raw_i = load_raw_csv("ired_two_to_many")
    rids_i, off_i, X_i = load_flip2_embeddings("ired_two_to_many", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    all_bo.append(run_strict_bo("IRED (4.4k, 650M)", [raw_i[r][0] for r in rids_i],
                                np.array([raw_i[r][1] for r in rids_i]), X_i, None, "geno_rbf"))

    raw_h = load_raw_csv("hydro_low_to_high")
    rids_h, off_h, X_h3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_h8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_h["test"]
    rng_s = np.random.default_rng(77)
    sub_h = rng_s.choice(te_e - te_s, size=5000, replace=False)
    all_bo.append(run_strict_bo("Hydro Core (5k, 3B)", [raw_h[rids_h[te_s + i]][0] for i in sub_h],
                                np.array([raw_h[rids_h[te_s + i]][1] for i in sub_h]),
                                X_h3b[te_s + sub_h], X_h8m[te_s + sub_h], "hybrid"))

    raw_n = load_raw_csv("nucb_two_to_many")
    rids_n, off_n, X_n3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_n8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_n["test"]
    rng_n = np.random.default_rng(88)
    sub_n = rng_n.choice(te_e - te_s, size=5000, replace=False)
    y_n = np.array([raw_n[rids_n[te_s + i]][1] for i in sub_n])
    all_bo.append(run_strict_bo("Nuclease B (5k, 3B)", [raw_n[rids_n[te_s + i]][0] for i in sub_n],
                                y_n, X_n3b[te_s + sub_n], X_n8m[te_s + sub_n], "hybrid",
                                hit_mask_override=(y_n >= 2.0)))

    out_p = OUT / "v3_bo_strict.json"
    out_p.write_text(json.dumps(all_bo, indent=2))
    print(f"\nSAVED {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
