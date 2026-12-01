"""v3.5 upgrade experiments for arXiv preprint & RSC Digital Discovery submission:
  1. Exact finite-population without-replacement Uniform Positive-Class screening (Proposition 1b)
     with full per-seed uncertainty quantification (mean, SEM, worst-seed min/max) across
     all 11 screening settings and all 10 96-well disagreement-audit regimes.
  2. Unified Closed-Loop 'Screen + Disagreement Audit' Bayesian Optimization (Audit-in-BO) across:
     - Campaign 1 (Mid-campaign regime flip): Nuclease B (5k) Cold-Start Zero-Shot ESM-2 650M LLR
       in Round 1 -> Matérn-5/2 GP-UCB (ESM-2 3B) in Rounds 2-5 (5 rounds x 96 wells, 10 seeds).
     - Campaign 2 (Oracle-dominated): TrpB (5k, ESM-2 650M GP-UCB, 5 rounds x 96 wells, 10 seeds).
     - Campaign 3 (Oracle-dominated): Hydro Core (5k, ESM-2 3B GP-UCB, 5 rounds x 96 wells, 10 seeds).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V2_POSTER = OUT.parent / "ml4molecules-poster-v2"
sys.path.insert(0, str(V2_POSTER))
sys.path.insert(0, str(OUT))

from killtest_phase1 import build_mutation_matrix, fit_predict_hybrid_kernel, load_flip2_embeddings, load_raw_csv
from benchmark_bo_5round import fit_gp_matern52_from_dist, precompute_scaled_dists
from benchmark_mondrian import marginal_conformal_screen
from run_v3_benchmarks import (
    choose_pass1_threshold,
    load_all_datasets,
    sample_pass2_bernoulli,
    strict_uniform_pos_screen,
    strict_weighted_pos_screen,
)


def mean_sem_minmax(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    sem = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return dict(
        mean=float(arr.mean()),
        sem=sem,
        min=float(arr.min()),
        max=float(arr.max()),
    )


# ---------------------------------------------------------------------------
# Part 1: Exact Without-Replacement Uniform Pos-Class + Full +/-SEM & Worst-Seed
# ---------------------------------------------------------------------------

def eval_conformal_wor_with_uq(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
                               hit_mask, K_total=500, k_batch=48, p_hi=0.20, q_hi=0.50,
                               seeds=tuple(range(101, 111)), reference=None):
    N = len(y)
    M, _ = build_mutation_matrix(seqs, reference=reference)
    recs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        K_eff = min(K_total, int(0.45 * N))
        K1 = int(0.50 * K_eff)
        K2 = K_eff - K1

        perm = rng.permutation(N)
        fit_ix, rem_ix = perm[:K1], perm[K1:]
        X_fit = X_cheap[fit_ix] if X_cheap is not None else None
        X_rem = X_cheap[rem_ix] if X_cheap is not None else None
        s_rem = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[rem_ix], X_rem, seed=seed, mode=mode)

        t_pass1 = t_oracle[fit_ix]
        t_rem = t_oracle[rem_ix]
        n_rem = len(rem_ix)

        # EXACT WITHOUT-REPLACEMENT Pass-2 split for Uniform Pos-Class (Proposition 1b)
        cal_u_rel = rng.choice(n_rem, size=K2, replace=False)
        mask_u = np.zeros(n_rem, dtype=bool)
        mask_u[cal_u_rel] = True
        ev_u_rel = np.flatnonzero(~mask_u)
        o48_u = np.argsort(-t_rem[ev_u_rel])[:k_batch]

        # Exact Bernoulli-mixture Pass-2 draw for Weighted Pos-Class (Proposition 1)
        n_hi = min(n_rem - 20, max(k_batch + 20, int(p_hi * n_rem)))
        order = np.argsort(-s_rem)
        hi_pool, lo_pool = order[:n_hi], order[n_hi:]
        cal_w_rel, w_cal, w_hi, w_lo = sample_pass2_bernoulli(rng, hi_pool, lo_pool, K2, q_hi=q_hi)
        cal_w_uniq = np.unique(cal_w_rel)
        mask_w = np.zeros(n_rem, dtype=bool)
        mask_w[cal_w_uniq] = True
        ev_w_rel = np.flatnonzero(~mask_w)
        hi_set = np.zeros(n_rem, dtype=bool)
        hi_set[hi_pool] = True
        w_ev = np.where(hi_set[ev_w_rel], w_hi, w_lo)
        o48_w = np.argsort(-t_rem[ev_w_rel])[:k_batch]

        a = 0.10
        tau_u = choose_pass1_threshold(t_pass1, K2, 1.0, a, len(ev_u_rel), k_batch)
        tau_w = choose_pass1_threshold(t_pass1, K2, w_lo, a, len(ev_w_rel), k_batch)

        kp_mr = marginal_conformal_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], s_rem[ev_u_rel], k_batch, alpha=a)
        ch_mr = kp_mr[np.argsort(-t_rem[ev_u_rel][kp_mr])[:k_batch]]
        u_pos_mask = t_rem[ev_u_rel] >= tau_u
        mr_pos_cov = float(np.isin(np.flatnonzero(u_pos_mask), kp_mr).mean()) if u_pos_mask.any() else 1.0

        kp_up, m_pos_u = strict_uniform_pos_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], tau_u, s_rem[ev_u_rel], k_batch, alpha=a)
        ch_up = kp_up[np.argsort(-t_rem[ev_u_rel][kp_up])[:k_batch]]
        up_pos_cov = float(np.isin(np.flatnonzero(u_pos_mask), kp_up).mean()) if u_pos_mask.any() else 1.0

        kp_wp, m_pos_w, _ = strict_weighted_pos_screen(
            s_rem[cal_w_rel], t_rem[cal_w_rel], w_cal, tau_w,
            s_rem[ev_w_rel], w_ev, k_batch, alpha=a,
        )
        ch_wp = kp_wp[np.argsort(-t_rem[ev_w_rel][kp_wp])[:k_batch]]
        w_pos_mask = t_rem[ev_w_rel] >= tau_w
        wp_pos_cov = float(np.isin(np.flatnonzero(w_pos_mask), kp_wp).mean()) if w_pos_mask.any() else 1.0

        K_u_paid = K1 + K2  # exact without replacement: zero duplicates!
        K_w_paid = K1 + len(cal_w_uniq)

        recs.append(dict(
            mr_pos_cov=mr_pos_cov, mr_rec=len(set(ch_mr) & set(o48_u)) / k_batch,
            mr_save=1.0 - (K_u_paid + len(kp_mr)) / N,
            up_pos_cov=up_pos_cov, up_rec=len(set(ch_up) & set(o48_u)) / k_batch,
            up_save=1.0 - (K_u_paid + len(kp_up)) / N, up_npos=float(m_pos_u),
            wp_pos_cov=wp_pos_cov, wp_rec=len(set(ch_wp) & set(o48_w)) / k_batch,
            wp_save=1.0 - (K_w_paid + len(kp_wp)) / N, wp_npos=float(m_pos_w),
        ))

    return dict(
        landscape=name, oracle=oracle_name, mode=mode, N=N,
        metrics={k: mean_sem_minmax([r[k] for r in recs]) for k in recs[0]},
    )


def eval_audit_wor_with_uq(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
                           hit_mask, K_total=500, B=96, audit_ms=(2, 4, 8, 12),
                           seeds=tuple(range(101, 111)), reference=None):
    N = len(y)
    M, _ = build_mutation_matrix(seqs, reference=reference)
    seed_recs = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        K_eff = min(K_total, int(0.45 * N))
        K1 = int(0.50 * K_eff)
        K2 = K_eff - K1

        perm = rng.permutation(N)
        fit_ix, rem_ix = perm[:K1], perm[K1:]
        X_fit = X_cheap[fit_ix] if X_cheap is not None else None
        X_rem = X_cheap[rem_ix] if X_cheap is not None else None
        s_rem = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[rem_ix], X_rem, seed=seed, mode=mode)

        n_rem = len(rem_ix)
        # EXACT WITHOUT-REPLACEMENT Pass-2 split (Proposition 1b)
        cal_rel = rng.choice(n_rem, size=K2, replace=False)
        mask = np.zeros(n_rem, dtype=bool)
        mask[cal_rel] = True
        ev_rel = np.flatnonzero(~mask)

        s_ev = s_rem[ev_rel]
        t_ev = t_oracle[rem_ix[ev_rel]]
        h_ev = hit_mask[rem_ix[ev_rel]]

        tau_u = choose_pass1_threshold(t_oracle[fit_ix], K2, 1.0, 0.10, len(ev_rel), B)
        kp_up, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_oracle[rem_ix[cal_rel]], tau_u, s_ev, B, alpha=0.10)
        oracle_calls_frac = (K1 + K2 + len(kp_up)) / N

        full_96 = np.argsort(-t_ev)[:B]
        A_rank = kp_up[np.argsort(-t_ev[kp_up])]
        B_rank = np.argsort(-s_ev)
        up_96 = A_rank[:B]
        surr_96 = B_rank[:B]

        split50, used50 = [], set()
        ia = ib = 0
        while len(split50) < B:
            while ia < len(A_rank) and int(A_rank[ia]) in used50:
                ia += 1
            if ia < len(A_rank) and len(split50) < B:
                x = int(A_rank[ia]); split50.append(x); used50.add(x); ia += 1
            while ib < len(B_rank) and int(B_rank[ib]) in used50:
                ib += 1
            if ib < len(B_rank) and len(split50) < B:
                x = int(B_rank[ib]); split50.append(x); used50.add(x); ib += 1
        split50 = np.array(split50, dtype=int)

        n_ev = len(s_ev)
        rB = np.empty(n_ev, dtype=np.float64); rB[B_rank] = np.arange(1, n_ev + 1, dtype=np.float64)
        rA = np.full(n_ev, float(len(A_rank) + n_ev), dtype=np.float64); rA[A_rank] = np.arange(1, len(A_rank) + 1, dtype=np.float64)
        rrf_96 = np.argsort(-(1.0 / (60.0 + rA) + 1.0 / (60.0 + rB)))[:B]

        h_full = float(h_ev[full_96].sum())
        h_up = float(h_ev[up_96].sum())
        h_surr = float(h_ev[surr_96].sum())
        h_50 = float(h_ev[split50].sum())
        h_rrf = float(h_ev[rrf_96].sum())
        h_best = max(h_full, h_surr)

        A48, B48 = A_rank[:48], B_rank[:48]
        setB48, setA48 = set(B48.tolist()), set(A48.tolist())
        D_A = np.array([int(x) for x in A48 if int(x) not in setB48], dtype=int)
        D_B = np.array([int(x) for x in B48 if int(x) not in setA48], dtype=int)
        d_diff = len(D_A)
        true_winner = "A" if h_up > h_surr else ("B" if h_surr > h_up else "tie")

        rec = dict(
            h_full=h_full, h_screen=h_up, h_surr=h_surr, h_50=h_50, h_rrf=h_rrf, h_best=h_best,
            reg_full=h_best - h_full, reg_surr=h_best - h_surr, reg_screen=h_best - h_up,
            reg_50=h_best - h_50, reg_rrf=h_best - h_rrf,
            d_diff=float(d_diff), save=1.0 - oracle_calls_frac,
        )
        for m in audit_ms:
            m_eff = min(m, d_diff)
            if m_eff < 2:
                h_ag, acc = h_up, 1.0
            else:
                mc_h, mc_acc = [], []
                for _ in range(200):
                    aud_A = rng.choice(D_A, size=m_eff, replace=False)
                    aud_B = rng.choice(D_B, size=m_eff, replace=False)
                    cA, cB = int(h_ev[aud_A].sum()), int(h_ev[aud_B].sum())
                    used = set(aud_A.tolist()) | set(aud_B.tolist())
                    if cA > cB or (cA == cB and rng.random() < 0.5):
                        win = "A"
                        rem = [int(x) for x in A_rank if int(x) not in used][: B - 2 * m_eff]
                    else:
                        win = "B"
                        rem = [int(x) for x in B_rank if int(x) not in used][: B - 2 * m_eff]
                    plate = np.array(list(used) + rem, dtype=int)
                    mc_h.append(int(h_ev[plate].sum()))
                    if true_winner != "tie":
                        mc_acc.append(1.0 if win == true_winner else 0.0)
                h_ag = float(np.mean(mc_h))
                acc = float(np.mean(mc_acc)) if mc_acc else 0.5
            rec[f"h_aud_{2*m}"] = h_ag
            rec[f"reg_aud_{2*m}"] = h_best - h_ag
            rec[f"acc_aud_{2*m}"] = acc
        seed_recs.append(rec)

    return dict(
        landscape=name, oracle=oracle_name, mode=mode,
        metrics={k: mean_sem_minmax([r[k] for r in seed_recs]) for k in seed_recs[0]},
        d_diff_min=int(np.min([r["d_diff"] for r in seed_recs])),
    )


# ---------------------------------------------------------------------------
# Part 2: Unified Closed-Loop 'Screen + Disagreement Audit' BO (5 Rounds x 96w)
# ---------------------------------------------------------------------------

def run_audit_in_bo_campaign(
    name: str,
    seqs: list[str],
    y: np.ndarray,
    hit_mask: np.ndarray,
    X_heavy: np.ndarray,
    X_cheap: np.ndarray | None,
    surr_mode_bo: str,
    t_r1_zeroshot: np.ndarray | None = None,
    surr_mode_r1: str = "geno_rbf",
    n_init: int = 48,
    batch_size: int = 96,
    n_rounds: int = 5,
    K_cal: int = 400,
    audit_m: int = 8,
    seeds: tuple[int, ...] = tuple(range(1, 11)),
) -> dict:
    """Closed-loop 5-round campaign uniting without-replacement Uniform Pos-Class screening
    AND 8+8 disagreement auditing inside the same round-by-round 96-well experimental budget.
    If t_r1_zeroshot is provided, Round 1 starts with 0 assay labels using Zero-Shot LLR
    (where the surrogate beats the oracle), and Rounds 2-5 switch to Matérn-5/2 GP-UCB
    trained on all cumulative measured wells (where the oracle beats the surrogate).
    """
    N = len(y)
    M, _ = build_mutation_matrix(seqs)
    D_heavy = precompute_scaled_dists(X_heavy)
    below_med = np.flatnonzero(y <= np.median(y))

    policies = ["full_oracle", "direct_swap", "screen_only", "rrf_static", "screen_audit_bo"]
    res = {p: {"cum_hits": [], "round_hits": [], "oracle_calls": [], "surr_picked_by_rd": []} for p in policies}

    for seed in seeds:
        rng_init = np.random.default_rng(3000 + seed)
        init_ix = [] if t_r1_zeroshot is not None else rng_init.choice(below_med, size=n_init, replace=False).tolist()

        for pol in policies:
            rng = np.random.default_rng(4000 + seed * 37 + policies.index(pol))
            observed = list(init_ix)
            obs_set = set(observed)
            total_calls = 0
            rd_hits = []
            surr_picked = []

            for rd in range(n_rounds):
                unobs = np.array([i for i in range(N) if i not in obs_set], dtype=int)
                use_zs = (rd == 0 and t_r1_zeroshot is not None)
                s_mode = surr_mode_r1 if use_zs else surr_mode_bo
                X_ch_use = None if (use_zs and s_mode == "geno_rbf") else X_cheap

                def eval_oracle(global_ix: np.ndarray) -> np.ndarray:
                    if use_zs:
                        return t_r1_zeroshot[global_ix]
                    return fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], global_ix, beta=1.0)

                if pol == "full_oracle":
                    t_all = eval_oracle(unobs)
                    total_calls += len(unobs)
                    chosen_g = unobs[np.argsort(-t_all)[:batch_size]]
                    picked_surr = 0.0
                else:
                    K_eff = min(K_cal, int(0.35 * len(unobs)))
                    K1 = int(0.50 * K_eff)
                    K2 = K_eff - K1
                    perm = rng.permutation(len(unobs))

                    if pol == "direct_swap":
                        q_g = unobs[perm[:K_eff]]
                        r_g = unobs[perm[K_eff:]]
                        t_q = eval_oracle(q_g)
                        total_calls += len(q_g)
                        Xq = X_ch_use[q_g] if X_ch_use is not None else None
                        Xr = X_ch_use[r_g] if X_ch_use is not None else None
                        s_r = fit_predict_hybrid_kernel(M[q_g], Xq, t_q, M[r_g], Xr, seed=seed * 20 + rd, mode=s_mode)
                        # Pure surrogate ranking on r_g (consistent with 1-shot direct swap; exclude q_g or merge)
                        # Combine: rank unobserved by surrogate trained on K_eff unlabeled oracle calls
                        s_all = fit_predict_hybrid_kernel(M[q_g], Xq, t_q, M[unobs], X_ch_use[unobs] if X_ch_use is not None else None,
                                                          seed=seed * 20 + rd, mode=s_mode)
                        chosen_g = unobs[np.argsort(-s_all)[:batch_size]]
                        picked_surr = 1.0
                    else:
                        fit_g = unobs[perm[:K1]]
                        rem_g = unobs[perm[K1:]]
                        t_fit = eval_oracle(fit_g)
                        total_calls += len(fit_g)
                        Xf = X_ch_use[fit_g] if X_ch_use is not None else None
                        Xr = X_ch_use[rem_g] if X_ch_use is not None else None
                        s_rem = fit_predict_hybrid_kernel(M[fit_g], Xf, t_fit, M[rem_g], Xr, seed=seed * 20 + rd, mode=s_mode)

                        n_rem = len(rem_g)
                        # Exact without-replacement Pass-2 split (Proposition 1b)
                        cal_rel = rng.choice(n_rem, size=K2, replace=False)
                        mask = np.zeros(n_rem, dtype=bool)
                        mask[cal_rel] = True
                        ev_rel = np.flatnonzero(~mask)

                        t_cal = eval_oracle(rem_g[cal_rel])
                        total_calls += len(cal_rel)
                        tau_1 = choose_pass1_threshold(t_fit, K2, 1.0, 0.10, len(ev_rel), batch_size)
                        kp_ev, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_cal, tau_1, s_rem[ev_rel], batch_size, alpha=0.10)
                        keep_g = rem_g[ev_rel[kp_ev]]
                        t_keep = eval_oracle(keep_g)
                        total_calls += len(keep_g)

                        # Candidate pool for ranking: ev_rel (strictly disjoint from calibration)
                        # A_rank: screened oracle ranking over keep_g (+ fit/cal scored exact, or keep_g directly)
                        # Include exact-scored fit_g and cal_g inside A_rank so no high-scoring queried candidate is wasted
                        evald_g = np.concatenate([fit_g, rem_g[cal_rel], keep_g])
                        evald_t = np.concatenate([t_fit, t_cal, t_keep])
                        A_rank_g = evald_g[np.argsort(-evald_t)]
                        # Surrogate ranking B_rank over all unobserved (using Pass-1 surrogate fit)
                        s_unobs = np.empty(len(unobs), dtype=np.float64)
                        s_unobs[perm[K1:]] = s_rem
                        # Predict on fit_g too using same fitted surrogate
                        s_fit_pred = fit_predict_hybrid_kernel(M[fit_g], Xf, t_fit, M[fit_g], Xf, seed=seed * 20 + rd, mode=s_mode)
                        s_unobs[perm[:K1]] = s_fit_pred
                        B_rank_g = unobs[np.argsort(-s_unobs)]

                        if pol == "screen_only":
                            chosen_g = A_rank_g[:batch_size]
                            picked_surr = 0.0
                        elif pol == "rrf_static":
                            g2idx = {int(g): i for i, g in enumerate(unobs)}
                            n_u = len(unobs)
                            rB = np.empty(n_u, dtype=np.float64)
                            for rk, g in enumerate(B_rank_g, 1):
                                rB[g2idx[int(g)]] = float(rk)
                            rA = np.full(n_u, float(len(A_rank_g) + n_u), dtype=np.float64)
                            for rk, g in enumerate(A_rank_g, 1):
                                rA[g2idx[int(g)]] = float(rk)
                            chosen_g = unobs[np.argsort(-(1.0 / (60.0 + rA) + 1.0 / (60.0 + rB)))[:batch_size]]
                            picked_surr = 0.5
                        else:  # screen_audit_bo
                            A_top = A_rank_g[:48]
                            B_top = B_rank_g[:48]
                            setB = set(int(x) for x in B_top)
                            setA = set(int(x) for x in A_top)
                            D_A = np.array([int(x) for x in A_top if int(x) not in setB], dtype=int)
                            D_B = np.array([int(x) for x in B_top if int(x) not in setA], dtype=int)
                            m_eff = min(audit_m, len(D_A), len(D_B))
                            if m_eff < 2:
                                chosen_g = A_rank_g[:batch_size]
                                picked_surr = 0.0
                            else:
                                aud_A = rng.choice(D_A, size=m_eff, replace=False)
                                aud_B = rng.choice(D_B, size=m_eff, replace=False)
                                cA = int(hit_mask[aud_A].sum())
                                cB = int(hit_mask[aud_B].sum())
                                used = set(int(x) for x in aud_A) | set(int(x) for x in aud_B)
                                if cA > cB or (cA == cB and rng.random() < 0.5):
                                    picked_surr = 0.0
                                    rem = [int(x) for x in A_rank_g if int(x) not in used][: batch_size - 2 * m_eff]
                                else:
                                    picked_surr = 1.0
                                    rem = [int(x) for x in B_rank_g if int(x) not in used][: batch_size - 2 * m_eff]
                                chosen_g = np.array(list(used) + rem, dtype=int)

                new_hits = int(hit_mask[chosen_g].sum())
                rd_hits.append(new_hits)
                surr_picked.append(picked_surr)
                for g in chosen_g:
                    gi = int(g)
                    if gi not in obs_set:
                        observed.append(gi)
                        obs_set.add(gi)

            res[pol]["round_hits"].append(rd_hits)
            res[pol]["cum_hits"].append(float(sum(rd_hits)))
            res[pol]["oracle_calls"].append(float(total_calls))
            res[pol]["surr_picked_by_rd"].append(surr_picked)

    full_calls = float(np.mean(res["full_oracle"]["oracle_calls"]))
    out = {"campaign": name, "N": N, "batch_size": batch_size, "n_rounds": n_rounds, "policies": {}}
    print(f"\n=== AUDIT-IN-BO: {name} (N={N}, 5x{batch_size}w, 10 seeds) ===", flush=True)
    for pol in policies:
        rh = np.array(res[pol]["round_hits"], dtype=np.float64)
        ch = np.array(res[pol]["cum_hits"], dtype=np.float64)
        sp_arr = np.array(res[pol]["surr_picked_by_rd"], dtype=np.float64)
        calls = float(np.mean(res[pol]["oracle_calls"]))
        red = full_calls / max(1.0, calls)
        out["policies"][pol] = dict(
            cum_hits=mean_sem_minmax(ch.tolist()),
            round_hits_mean=[float(x) for x in rh.mean(axis=0)],
            round_hits_sem=[float(x) for x in rh.std(axis=0, ddof=1) / math.sqrt(len(seeds))],
            cum_traj_mean=[float(x) for x in np.cumsum(rh, axis=1).mean(axis=0)],
            cum_traj_sem=[float(x) for x in np.cumsum(rh, axis=1).std(axis=0, ddof=1) / math.sqrt(len(seeds))],
            oracle_calls_pct=100.0 * calls / full_calls,
            call_reduction=red,
            surr_chosen_rate_by_rd=[float(x) for x in sp_arr.mean(axis=0)],
        )
        r1_m = rh[:, 0].mean()
        r25_m = rh[:, 1:].sum(axis=1).mean()
        print(
            f"  {pol:16s} | Total={ch.mean():5.1f}±{ch.std(ddof=1)/math.sqrt(len(seeds)):4.1f} "
            f"(min={ch.min():5.1f}) | R1={r1_m:4.1f}, R2-5={r25_m:5.1f} | "
            f"calls={100*calls/full_calls:5.1f}% ({red:4.2f}x) | surr_rate={[round(x,2) for x in sp_arr.mean(axis=0)]}",
            flush=True,
        )
    return out


def main():
    t0 = time.perf_counter()
    ds = load_all_datasets()

    # ---- Part 1: Exact Without-Replacement 11-Setting Screening + 10-Regime Audit with +/-SEM & Worst-Seed ----
    specs11 = [
        ("GFP (2k)", "Ridge(esm1v)", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "hybrid", ds["gfp"]["hit"], 500, ds["gfp"]["ref"]),
        ("NucB (10k)", "ZeroShot-LLR", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_zs"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None),
        ("NucB (10k)", "Ridge(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_ridge"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "plm_affine", ds["hydro"]["hit"], 500, None),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None),
        ("Hydro (10k)", "GP-UCB(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_gp"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None),
        ("TrpB (5k)", "Ridge(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_ridge"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"]),
        ("TrpB (5k)", "GP-UCB(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_gp"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"]),
        ("Amylase (601)", "Ridge(650M)", ds["amylase"]["seqs"], ds["amylase"]["y"], ds["amylase"]["t_ridge"], None, "geno_rbf", ds["amylase"]["hit"], 250, ds["amylase"]["ref"]),
    ]

    print("=== PART 1A: EXACT WITHOUT-REPLACEMENT CONFORMAL (11 SETTINGS, +/-SEM & MIN) ===", flush=True)
    wor11 = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in specs11:
        r = eval_conformal_wor_with_uq(name, oname, seqs, y, t_o, X8, mode, hit, K_total=K_tot, reference=ref)
        wor11.append(r)
        m = r["metrics"]
        print(
            f"  {name:14s} {oname:12s} {mode:10s} | "
            f"UP_cov={m['up_pos_cov']['mean']*100:5.1f}±{m['up_pos_cov']['sem']*100:3.1f}% (min {m['up_pos_cov']['min']*100:4.1f}%) | "
            f"UP_rec={m['up_rec']['mean']*100:5.1f}±{m['up_rec']['sem']*100:3.1f}% (min {m['up_rec']['min']*100:4.1f}%) | "
            f"UP_sav={m['up_save']['mean']*100:5.1f}±{m['up_save']['sem']*100:3.1f}%",
            flush=True,
        )

    audit_specs = [
        ("GFP (2k)", "Ridge(esm1v)", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "geno_rbf", ds["gfp"]["hit"], 500, ds["gfp"]["ref"]),
        ("NucB (10k)", "ZeroShot-LLR", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_zs"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None),
        ("NucB (10k)", "Ridge(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_ridge"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None),
        ("Hydro (10k)", "GP-UCB(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_gp"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None),
        ("TrpB (5k)", "Ridge(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_ridge"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"]),
        ("TrpB (5k)", "GP-UCB(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_gp"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"]),
        ("Amylase (601)", "Ridge(650M)", ds["amylase"]["seqs"], ds["amylase"]["y"], ds["amylase"]["t_ridge"], None, "geno_rbf", ds["amylase"]["hit"], 250, ds["amylase"]["ref"]),
        ("Amylase (601)", "GP-UCB(650M)", ds["amylase"]["seqs"], ds["amylase"]["y"], ds["amylase"]["t_gp"], None, "geno_rbf", ds["amylase"]["hit"], 250, ds["amylase"]["ref"]),
    ]

    print("\n=== PART 1B: EXACT WITHOUT-REPLACEMENT 96-WELL AUDIT (10 REGIMES, +/-SEM & WORST-SEED) ===", flush=True)
    wor_audit10 = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in audit_specs:
        r = eval_audit_wor_with_uq(name, oname, seqs, y, t_o, X8, mode, hit, K_total=K_tot, reference=ref)
        wor_audit10.append(r)
        m = r["metrics"]
        print(
            f"  {name:14s} {oname:12s} | "
            f"Full={m['h_full']['mean']:4.1f}±{m['h_full']['sem']:3.1f} | "
            f"Surr={m['h_surr']['mean']:4.1f}±{m['h_surr']['sem']:3.1f} | "
            f"RRF={m['h_rrf']['mean']:4.1f}±{m['h_rrf']['sem']:3.1f} | "
            f"Aud16={m['h_aud_16']['mean']:4.1f}±{m['h_aud_16']['sem']:3.1f} "
            f"(reg={m['reg_aud_16']['mean']:4.1f}, max_seed={m['reg_aud_16']['max']:4.1f}) | "
            f"sav={m['save']['mean']*100:4.1f}%",
            flush=True,
        )

    for lbl, hk, rk in [
        ("Full Oracle", "h_full", "reg_full"),
        ("Direct Surr", "h_surr", "reg_surr"),
        ("Screen Only", "h_screen", "reg_screen"),
        ("Fixed 50/50", "h_50", "reg_50"),
        ("Rank Fusion", "h_rrf", "reg_rrf"),
        ("Audit 4w", "h_aud_4", "reg_aud_4"),
        ("Audit 8w", "h_aud_8", "reg_aud_8"),
        ("Audit 16w", "h_aud_16", "reg_aud_16"),
        ("Audit 24w", "h_aud_24", "reg_aud_24"),
    ]:
        mh = np.mean([r["metrics"][hk]["mean"] for r in wor_audit10])
        mr = np.mean([r["metrics"][rk]["mean"] for r in wor_audit10])
        wr = np.max([r["metrics"][rk]["mean"] for r in wor_audit10])
        print(f"  AGG {lbl:12s} | mean_hits={mh:5.2f} | mean_reg={mr:5.2f} | worst_regime_reg={wr:5.2f}", flush=True)

    # ---- Part 2: Closed-Loop Audit-in-BO ----
    bo_campaigns = []

    # Campaign 1: Mid-Campaign Regime Flip — Nuclease B (5k subsample of 10k test with Zero-Shot LLR + 3B + 8M)
    raw_n = load_raw_csv("nucb_two_to_many")
    rids_n, off_n, X_n3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_n8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_n["test"]
    zs = np.load(ROOT / "ml4molecules/artifacts/nucb_two_to_many/zero_shot/facebook--esm2_t33_650M_UR50D/combined.npz")
    zs_map = {int(r): float(s) for r, s in zip(zs["row_id"], zs["score"])}
    rng_n = np.random.default_rng(88)
    sub_n = rng_n.choice(te_e - te_s, size=5000, replace=False)
    seqs_n5 = [raw_n[rids_n[te_s + i]][0] for i in sub_n]
    y_n5 = np.array([raw_n[rids_n[te_s + i]][1] for i in sub_n], dtype=np.float64)
    t_zs5 = np.array([zs_map[rids_n[te_s + i]] for i in sub_n], dtype=np.float64)
    bo_campaigns.append(run_audit_in_bo_campaign(
        name="NucB Cold-Start (R1 Zero-Shot 650M -> R2-5 GP-UCB 3B)",
        seqs=seqs_n5, y=y_n5, hit_mask=(y_n5 >= 2.0),
        X_heavy=X_n3b[te_s + sub_n], X_cheap=X_n8m[te_s + sub_n],
        surr_mode_bo="hybrid", t_r1_zeroshot=t_zs5, surr_mode_r1="geno_rbf",
    ))

    # Campaign 2: TrpB (5k, 650M GP-UCB) — Oracle dominates every round
    raw_u = load_raw_csv("trpb_by_position")
    rids_u, off_u, X_u = load_flip2_embeddings("trpb_by_position", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    va_s, va_e = off_u["validation"]
    y_u = np.array([raw_u[r][1] for r in rids_u[va_s:va_e]], dtype=np.float64)
    bo_campaigns.append(run_audit_in_bo_campaign(
        name="TrpB (5k, 650M GP-UCB)",
        seqs=[raw_u[r][0] for r in rids_u[va_s:va_e]], y=y_u,
        hit_mask=(y_u >= float(np.quantile(y_u, 0.90))),
        X_heavy=X_u[va_s:va_e], X_cheap=None, surr_mode_bo="geno_rbf",
    ))

    # Campaign 3: Hydro Core (5k, 3B GP-UCB) — Oracle dominates every round
    raw_h = load_raw_csv("hydro_low_to_high")
    rids_h, off_h, X_h3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_h8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_sh, te_eh = off_h["test"]
    rng_h = np.random.default_rng(77)
    sub_h = rng_h.choice(te_eh - te_sh, size=5000, replace=False)
    y_h5 = np.array([raw_h[rids_h[te_sh + i]][1] for i in sub_h], dtype=np.float64)
    bo_campaigns.append(run_audit_in_bo_campaign(
        name="Hydro Core (5k, 3B GP-UCB)",
        seqs=[raw_h[rids_h[te_sh + i]][0] for i in sub_h], y=y_h5,
        hit_mask=(y_h5 >= float(np.quantile(y_h5, 0.90))),
        X_heavy=X_h3b[te_sh + sub_h], X_cheap=X_h8m[te_sh + sub_h], surr_mode_bo="hybrid",
    ))

    out = dict(
        exact_wor_conformal_11=wor11,
        exact_wor_audit_10=wor_audit10,
        audit_in_bo_campaigns=bo_campaigns,
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )
    out_p = OUT / "v35_upgrades.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nALL DONE -> {out_p} in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
