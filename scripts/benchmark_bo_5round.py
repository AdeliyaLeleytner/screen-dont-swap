"""Pillar 2 / Variant C + EPFL [053] Direct Bridge:
Full 5-Round Closed-Loop Bayesian Optimization Campaigns (exact EPFL [053] protocol:
  - Initialize with 48 below-median fitness variants
  - 5 BO rounds, batch size B = 48, 10 random seeds
  - Heavy Oracle: Matérn-5/2 GP-UCB atop ESM-2 650M / 3B (re-fit EVERY round as data grows!)
  - Metric: EPFL [053]'s headline Top-5% Cumulative Discovery Coverage vs. Total Heavy Oracle Calls!
) across 5 landscapes (TrpB [EPFL053], Alpha-Amylase [EPFL053], IRED [EPFL053], Hydro [3B], NucB [3B]).

Compares 6 agent policies:
  1. full_oracle : Heavy PLM GP-UCB on 100% of pool every round
  2. random      : Random search (EPFL [053] baseline)
  3. direct_swap : Query K_cal/round -> fit fast surrogate -> pick top-B directly
  4. marg_res_cf : Naive Marginal Residual Conformal Pre-Filter (fails in upper tail!)
  5. unif_pos_cf : Uniform Positive-Class Conformal Pre-Filter (Harvard [103] style)
  6. wt_pos_cf   : Ours — Two-Pass Importance-Weighted Positive-Class Conformal Pre-Filter
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from killtest_phase1 import (
    ROOT,
    OUT,
    build_mutation_matrix,
    fit_predict_hybrid_kernel,
    load_flip2_embeddings,
    load_raw_csv,
)
from benchmark_mondrian import marginal_conformal_screen
from test_weighted_pos_conformal import (
    uniform_pos_conformal_screen,
    weighted_pos_conformal_screen,
)


def fit_gp_matern52_from_dist(D_all: np.ndarray, tr_ix: np.ndarray, y_tr: np.ndarray,
                              eval_ix: np.ndarray, beta: float = 1.0) -> np.ndarray:
    ym = float(y_tr.mean())
    ys = float(y_tr.std()) + 1e-12
    yc = (y_tr - ym) / ys

    D_tr = D_all[np.ix_(tr_ix, tr_ix)].astype(np.float64)
    pos = D_tr[D_tr > 0]
    med_d = float(np.median(pos)) if len(pos) else 1.0

    def matern52(D, ell):
        r = np.sqrt(5.0) * D / ell
        return (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)

    best_mll, best_p = -float("inf"), (med_d, 0.05)
    for mult in (0.5, 1.0, 2.0):
        ell = med_d * mult
        K0 = matern52(D_tr, ell)
        for noise in (1e-2, 5e-2, 2e-1):
            K = K0.copy()
            K[np.diag_indices(len(K))] += noise
            try:
                L = np.linalg.cholesky(K)
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
                mll = -0.5 * float(yc @ alpha) - float(np.sum(np.log(np.diag(L))))
                if mll > best_mll:
                    best_mll, best_p = mll, (ell, noise)
            except np.linalg.LinAlgError:
                continue

    ell, noise = best_p
    K = matern52(D_tr, ell)
    K[np.diag_indices(len(K))] += noise
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))

    D_q = D_all[np.ix_(eval_ix, tr_ix)].astype(np.float64)
    K_q = matern52(D_q, ell)
    mu = ym + ys * (K_q @ alpha)
    V = np.linalg.solve(L, K_q.T)
    var = np.maximum(1e-9, 1.0 - np.sum(V ** 2, axis=0))
    return mu + beta * ys * np.sqrt(var)


def precompute_scaled_dists(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    scale = float(np.sqrt(np.mean(np.sum(Xc ** 2, axis=1)))) + 1e-12
    Xs = Xc / scale
    return cdist(Xs, Xs, metric="euclidean").astype(np.float32)


def run_bo_campaign(name: str, seqs: list[str], y: np.ndarray,
                    X_heavy: np.ndarray, X_cheap: np.ndarray | None,
                    surr_mode: str,
                    n_init: int = 48, batch_size: int = 48,
                    n_rounds: int = 5, K_cal_per_round: int = 360,
                    top_pct: float = 0.05,
                    hit_mask_override: np.ndarray | None = None,
                    seeds: tuple[int, ...] = tuple(range(1, 11))) -> dict:
    N = len(y)
    M, _ = build_mutation_matrix(seqs)
    if hit_mask_override is not None:
        top_mask = hit_mask_override.astype(bool)
    else:
        thr = float(np.quantile(y, 1.0 - top_pct))
        top_mask = y >= thr
    n_top_total = int(top_mask.sum())

    D_heavy = precompute_scaled_dists(X_heavy)
    below_med = np.flatnonzero(y <= np.median(y))

    policies = ["full_oracle", "random", "direct_swap", "marg_res_cf", "unif_pos_cf", "wt_pos_cf"]
    results = {p: {"cov_by_round": [], "oracle_calls": [], "best_y": [], "round_recall": []} for p in policies}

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
                        # Fit on ALL K_eff unlabeled oracle queries (same K_eff budget!)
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

                        if pol in ("marg_res_cf", "unif_pos_cf"):
                            cal_rel = np.arange(K2)
                            ev_rel = np.arange(K2, len(rem_g))
                            cal_g = rem_g[cal_rel]
                            t_cal = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], cal_g, beta=1.0)
                            total_oracle_calls += len(cal_g)
                            if pol == "marg_res_cf":
                                keep_ev = marginal_conformal_screen(s_rem[cal_rel], t_cal, s_rem[ev_rel], batch_size, alpha=0.10)
                            else:
                                keep_ev = uniform_pos_conformal_screen(s_rem[cal_rel], t_cal, s_rem[ev_rel], batch_size, alpha=0.10)
                            keep_g = rem_g[ev_rel[keep_ev]]
                            t_keep = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], keep_g, beta=1.0)
                            total_oracle_calls += len(keep_g)
                            evald_g = np.concatenate([fit_g, cal_g, keep_g])
                            evald_t = np.concatenate([t_fit, t_cal, t_keep])
                            chosen_global = evald_g[np.argsort(-evald_t)[:batch_size]]

                        elif pol == "wt_pos_cf":
                            K_hi = int(0.50 * K2)
                            K_lo = K2 - K_hi
                            n_rem = len(rem_g)
                            n_hi = max(K_hi + batch_size + 20, int(0.20 * n_rem))
                            n_hi = min(n_rem - K_lo - 10, n_hi)
                            p_hi_ex = n_hi / n_rem
                            p_lo_ex = 1.0 - p_hi_ex
                            order = np.argsort(-s_rem)
                            hi_pool, lo_pool = order[:n_hi], order[n_hi:]
                            cal_hi = rng.permutation(hi_pool)[:K_hi]
                            cal_lo = rng.permutation(lo_pool)[:K_lo]
                            cal_rel = np.concatenate([cal_hi, cal_lo])
                            w_hi = p_hi_ex / (K_hi / K2)
                            w_lo = p_lo_ex / (K_lo / K2)
                            w_cal = np.concatenate([np.full(K_hi, w_hi), np.full(K_lo, w_lo)])

                            cal_mask = np.zeros(n_rem, dtype=bool)
                            cal_mask[cal_rel] = True
                            ev_rel = np.flatnonzero(~cal_mask)
                            hi_set = np.zeros(n_rem, dtype=bool)
                            hi_set[hi_pool] = True
                            w_ev = np.where(hi_set[ev_rel], w_hi, w_lo)

                            cal_g = rem_g[cal_rel]
                            t_cal = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], cal_g, beta=1.0)
                            total_oracle_calls += len(cal_g)

                            keep_ev = weighted_pos_conformal_screen(
                                s_rem[cal_rel], t_cal, w_cal,
                                s_rem[ev_rel], w_ev, batch_size, alpha=0.10, pos_frac=0.02,
                            )
                            keep_g = rem_g[ev_rel[keep_ev]]
                            t_keep = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], keep_g, beta=1.0)
                            total_oracle_calls += len(keep_g)
                            evald_g = np.concatenate([fit_g, cal_g, keep_g])
                            evald_t = np.concatenate([t_fit, t_cal, t_keep])
                            chosen_global = evald_g[np.argsort(-evald_t)[:batch_size]]

                for idx_g in chosen_global:
                    if int(idx_g) not in obs_set:
                        observed.append(int(idx_g))
                        obs_set.add(int(idx_g))
                acquired = np.array(observed[n_init:], dtype=int)
                cov_epfl = float(top_mask[acquired].sum()) / max(1, n_top_total)
                cov_traj.append(cov_epfl)

            results[pol]["cov_by_round"].append(cov_traj)
            results[pol]["oracle_calls"].append(total_oracle_calls)
            results[pol]["best_y"].append(float(y[observed[n_init:]].max()))

    summary = {"landscape": name, "N": N, "n_top": n_top_total, "batch_size": batch_size, "n_rounds": n_rounds, "policies": {}}
    full_calls = float(np.mean(results["full_oracle"]["oracle_calls"]))
    for pol in policies:
        arr = np.array(results[pol]["cov_by_round"])
        calls = float(np.mean(results[pol]["oracle_calls"]))
        summary["policies"][pol] = dict(
            final_cov_mean=float(arr[:, -1].mean()),
            final_cov_sem=float(arr[:, -1].std(ddof=1) / math.sqrt(len(arr))),
            traj_mean=arr.mean(axis=0).tolist(),
            traj_sem=(arr.std(axis=0, ddof=1) / math.sqrt(len(arr))).tolist(),
            oracle_calls_mean=calls,
            oracle_calls_pct=float(calls / full_calls * 100.0) if full_calls > 0 else 0.0,
            speedup=float(full_calls / calls) if calls > 0 else float("inf"),
            best_y_mean=float(np.mean(results[pol]["best_y"])),
        )
    return summary


def main():
    t0 = time.perf_counter()
    all_bo = []

    # 1. TrpB [EPFL 053] — 5,000 validation pool (ESM2-650M GP-UCB)
    print(">>> [BO 1/5] TrpB [EPFL 053] (N=5,000, ESM2-650M GP-UCB)...")
    raw_u = load_raw_csv("trpb_by_position")
    rids_u, off_u, X_u = load_flip2_embeddings("trpb_by_position", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    va_s, va_e = off_u["validation"]
    all_bo.append(run_bo_campaign(
        "TrpB [EPFL053, 5k]", [raw_u[r][0] for r in rids_u[va_s:va_e]],
        np.array([raw_u[r][1] for r in rids_u[va_s:va_e]]), X_u[va_s:va_e], None,
        surr_mode="geno_rbf", n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=360, top_pct=0.05,
    ))

    # 2. Alpha-Amylase [EPFL 053] — full 3,004 cached ESM2-650M pool
    print(">>> [BO 2/5] Alpha-Amylase [EPFL 053] (N=3,004, ESM2-650M GP-UCB)...")
    raw_a = load_raw_csv("amylase_by_mutation")
    rids_a, _, X_a = load_flip2_embeddings("amylase_by_mutation", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    all_bo.append(run_bo_campaign(
        "Amylase [EPFL053, 3k]", [raw_a[r][0] for r in rids_a],
        np.array([raw_a[r][1] for r in rids_a]), X_a, None,
        surr_mode="geno_rbf", n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=300, top_pct=0.05,
    ))

    # 3. IRED [EPFL 053] — full 4,408 cached ESM2-650M pool
    print(">>> [BO 3/5] IRED [EPFL 053] (N=4,408, ESM2-650M GP-UCB)...")
    raw_i = load_raw_csv("ired_two_to_many")
    rids_i, _, X_i = load_flip2_embeddings("ired_two_to_many", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    all_bo.append(run_bo_campaign(
        "IRED [EPFL053, 4.4k]", [raw_i[r][0] for r in rids_i],
        np.array([raw_i[r][1] for r in rids_i]), X_i, None,
        surr_mode="geno_rbf", n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=360, top_pct=0.05,
    ))

    # 4. Hydrophobic Core (5,000 test pool, ESM2-3B GP-UCB + 8M hybrid!)
    print(">>> [BO 4/5] Hydrophobic Core (N=5,000, ESM2-3B GP-UCB + 8M hybrid)...")
    raw_h = load_raw_csv("hydro_low_to_high")
    rids_h, off_h, X_h3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_h8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_h["test"]
    sub = np.arange(te_s, min(te_e, te_s + 5000))
    all_bo.append(run_bo_campaign(
        "Hydro (5k, ESM2-3B)", [raw_h[rids_h[i]][0] for i in sub],
        np.array([raw_h[rids_h[i]][1] for i in sub]), X_h3b[sub], X_h8m[sub],
        surr_mode="hybrid", n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=360, top_pct=0.05,
    ))

    # 5. NucB (5,000 test pool, ESM2-3B GP-UCB + 8M hybrid!)
    print(">>> [BO 5/5] NucB (N=5,000, ESM2-3B GP-UCB + 8M hybrid)...")
    raw_n = load_raw_csv("nucb_two_to_many")
    rids_n, off_n, X_n3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_n8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_n["test"]
    sub_n = np.arange(te_s, min(te_e, te_s + 5000))
    y_n_sub = np.array([raw_n[rids_n[i]][1] for i in sub_n])
    all_bo.append(run_bo_campaign(
        "NucB (5k, ESM2-3B)", [raw_n[rids_n[i]][0] for i in sub_n],
        y_n_sub, X_n3b[sub_n], X_n8m[sub_n],
        surr_mode="hybrid", n_init=48, batch_size=48, n_rounds=5, K_cal_per_round=360,
        hit_mask_override=(y_n_sub >= 2.0),
    ))

    (OUT / "bo_5round_results.json").write_text(json.dumps(all_bo, indent=2))
    print(f"\nCompleted 5-round BO across 5 landscapes (10 seeds each) in {time.perf_counter()-t0:.1f}s")
    print("=" * 150)
    print(f"{'Landscape':22s} | {'FullOracle':12s} | {'Random':11s} | {'DirectSwap':12s} | {'MargResCF (Calls%)':22s} | {'UnifPosCF (Calls%)':22s} | {'OURS WtPosCF (Calls%, Spd)':27s}")
    print("-" * 150)
    for s in all_bo:
        p = s["policies"]
        def fmt(k_):
            return f"{p[k_]['final_cov_mean']*100:5.1f}±{p[k_]['final_cov_sem']*100:3.1f}%"
        print(
            f"{s['landscape']:22s} | {fmt('full_oracle'):12s} | {fmt('random'):11s} | {fmt('direct_swap'):12s} | "
            f"{fmt('marg_res_cf')} ({p['marg_res_cf']['oracle_calls_pct']:4.1f}%) | "
            f"{fmt('unif_pos_cf')} ({p['unif_pos_cf']['oracle_calls_pct']:4.1f}%) | "
            f"{fmt('wt_pos_cf')} ({p['wt_pos_cf']['oracle_calls_pct']:4.1f}%, {p['wt_pos_cf']['speedup']:.1f}x)"
        )
    print("=" * 150)


if __name__ == "__main__":
    main()
