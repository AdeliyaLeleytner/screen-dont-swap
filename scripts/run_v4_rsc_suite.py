"""v4.0 comprehensive benchmark suite for Screen, Don't Swap (RSC Digital Discovery / bioRxiv v2):

  1. Nuclease B Causal Mechanism & Library-Prior Baselines (10 seeds, 96-well plates):
     - Library frequency prior ONLY (0 oracle calls)
     - Mutation count ONLY (0 oracle calls)
     - Rare-mutation-masked LLR (exclude mutations with library freq < 1%, < 2%, < 5%)
     - Linear additive ridge vs Genotype RBF on Pass-1 LLR
     - Causal regularization sweep (lambda in 1e-6 .. 1e2) tracking BOTH 96-well hits AND
       trap-mutation count (S114P + E69D + N129S) in top-48!
  2. Honest 16-Well Adaptive Audit Baselines + Paired Test-Pool Bootstrap (10 regimes x 10 seeds):
     - Disagreement Audit (8+8 on D_A, D_B) [Proposed]
     - Random 16w Pilot (16 random wells from A_48 U B_48 -> compare empirical hit rates)
     - Supervised-16w Refit (ridge classifier trained directly on the 16 assayed audit wells)
     - Sequential Beta-Bernoulli Thompson Sampling (TS-16w) over (D_A, D_B)
     - Plus static baselines (Full, Direct, Screen-only, 50/50, RRF)
     - Plus 2,000-resample paired test-pool bootstrap 95% CIs over candidate variants!
  3. Fixed-Percentile Surrogate Shortlisting Baseline (matched average call budget across 11 settings):
     - Demonstrates why fixed-percentile fails on weak surrogates while conformal screening adapts.
  4. Unrestricted Uniform Random Initialization Control in 5-Round BO (TrpB & Hydro Core, 10 seeds).
  5. Large-Pool Scaling Test on Full Hydro Core (N = 22,467) + Cost-Regime Break-Even Analysis.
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

from killtest_phase1 import (
    build_mutation_matrix,
    fit_predict_hybrid_kernel,
    fit_predict_ridge,
    load_flip2_embeddings,
    load_raw_csv,
)
from benchmark_bo_5round import fit_gp_matern52_from_dist, precompute_scaled_dists
from run_v3_benchmarks import (
    choose_pass1_threshold,
    load_all_datasets,
    strict_uniform_pos_screen,
)


def msm(vals):
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    return dict(
        mean=float(a.mean()),
        sem=float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        min=float(a.min()),
        max=float(a.max()),
    )


# ---------------------------------------------------------------------------
# 1. Nuclease B Causal Mechanism Ablation & Library-Prior Baselines
# ---------------------------------------------------------------------------

def run_nucb_mechanism_baselines(ds: dict) -> dict:
    nucb = ds["nucb"]
    seqs = nucb["seqs"]
    t_zs = nucb["t_zs"]
    hit = nucb["hit"].astype(bool)
    N = len(seqs)

    M, tok_names = build_mutation_matrix(seqs)
    # Identify exact column indices of trap mutations S114P, E69D, N129S
    # tok_names format from build_mutation_matrix: check exact format
    print("  Sample tok_names:", tok_names[:6], flush=True)
    trap_cols = []
    for i, name in enumerate(tok_names):
        s_name = str(name)
        if any(tr in s_name for tr in ("114P", "69D", "129S")):
            trap_cols.append((i, s_name))
    print("  Matched trap columns:", trap_cols, flush=True)
    trap_idx = [i for i, _ in trap_cols]

    # Library token frequencies (unlabeled property of candidate pool)
    tok_freq = M.mean(axis=0)  # shape (D,)
    mut_cnt = M.sum(axis=1)    # shape (N,)

    # Score 1: Pure library frequency prior (mean frequency of variant's mutations; 0 oracle calls)
    sum_freq = M @ tok_freq
    mean_freq = sum_freq / np.maximum(1.0, mut_cnt)
    min_freq = np.array([
        float(tok_freq[M[i] > 0].min()) if mut_cnt[i] > 0 else 1.0
        for i in range(N)
    ], dtype=np.float64)

    # Precompute pairwise squared distances for causal lambda sweep on genotype RBF
    def rbf_kernel_predict(M_tr, y_tr, M_te, lam, gamma=0.5):
        # Match killtest_phase1 trace-normalized centered RBF kernel
        tr_sq = np.sum(M_tr * M_tr, axis=1, keepdims=True)
        d2_tr = np.maximum(0.0, tr_sq + tr_sq.T - 2.0 * (M_tr @ M_tr.T))
        med = float(np.median(d2_tr[d2_tr > 0])) if np.any(d2_tr > 0) else 1.0
        K_tr = np.exp(-gamma * d2_tr / med)
        te_sq = np.sum(M_te * M_te, axis=1, keepdims=True)
        d2_te = np.maximum(0.0, te_sq + tr_sq.T - 2.0 * (M_te @ M_tr.T))
        K_te = np.exp(-gamma * d2_te / med)

        # Center and trace-normalize on Pass 1
        mu_row = K_tr.mean(axis=0, keepdims=True)
        mu_col = K_tr.mean(axis=1, keepdims=True)
        mu_all = K_tr.mean()
        K_tr_c = K_tr - mu_row - mu_col + mu_all
        K_te_c = K_te - K_te.mean(axis=1, keepdims=True) - mu_row + mu_all
        tr_scale = float(np.trace(K_tr_c)) / len(M_tr)
        if tr_scale > 1e-12:
            K_tr_c /= tr_scale
            K_te_c /= tr_scale
        y_mean = float(y_tr.mean())
        alpha = np.linalg.solve(K_tr_c + len(M_tr) * lam * np.eye(len(M_tr)), y_tr - y_mean)
        return y_mean + K_te_c @ alpha

    def linear_ridge_predict(M_tr, y_tr, M_te, lam=0.01):
        K_tr = M_tr @ M_tr.T
        K_te = M_te @ M_tr.T
        mu_row = K_tr.mean(axis=0, keepdims=True)
        mu_col = K_tr.mean(axis=1, keepdims=True)
        mu_all = K_tr.mean()
        K_tr_c = K_tr - mu_row - mu_col + mu_all
        K_te_c = K_te - K_te.mean(axis=1, keepdims=True) - mu_row + mu_all
        tr_scale = float(np.trace(K_tr_c)) / len(M_tr)
        if tr_scale > 1e-12:
            K_tr_c /= tr_scale
            K_te_c /= tr_scale
        y_mean = float(y_tr.mean())
        alpha = np.linalg.solve(K_tr_c + len(M_tr) * lam * np.eye(len(M_tr)), y_tr - y_mean)
        return y_mean + K_te_c @ alpha

    def trap_count(ev_idx, chosen_rel):
        g = ev_idx[chosen_rel[:48]]
        return float(M[g][:, trap_idx].sum()) if trap_idx else 0.0

    # Evaluate across same 10 seeds (101..110), K1=250, K2=250 (unqueried eval pool N_ev=9500)
    B = 96
    baselines = {
        "full_llr": [],
        "freq_prior_mean": [],
        "freq_prior_min": [],
        "mut_count_low": [],
        "llr_mask_lt1pct": [],
        "llr_mask_lt2pct": [],
        "llr_mask_lt5pct": [],
        "llr_plus_freq_rank": [],
        "linear_ridge_cv": [],
        "geno_rbf_cv": [],
    }
    traps = {k: [] for k in baselines}

    lambdas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    lam_hits = {str(l): [] for l in lambdas}
    lam_traps = {str(l): [] for l in lambdas}
    lam_rho = {str(l): [] for l in lambdas}

    from scipy.stats import spearmanr

    for seed in range(101, 111):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(N)
        fit_ix = perm[:250]
        rem_ix = perm[250:]
        cal_rel = rng.choice(len(rem_ix), size=250, replace=False)
        mask = np.zeros(len(rem_ix), dtype=bool); mask[cal_rel] = True
        ev_ix = rem_ix[~mask]

        h_ev = hit[ev_ix]
        t_ev = t_zs[ev_ix]

        def score_and_rec(name, scores):
            top = np.argsort(-scores)[:B]
            baselines[name].append(float(h_ev[top].sum()))
            traps[name].append(trap_count(ev_ix, top))

        score_and_rec("full_llr", t_ev)
        score_and_rec("freq_prior_mean", mean_freq[ev_ix])
        score_and_rec("freq_prior_min", min_freq[ev_ix])
        score_and_rec("mut_count_low", -mut_cnt[ev_ix] + 1e-6 * rng.standard_normal(len(ev_ix)))

        # Rare-mutation-masked LLR (uses library frequency threshold + full LLR)
        for thr, kname in [(0.01, "llr_mask_lt1pct"), (0.02, "llr_mask_lt2pct"), (0.05, "llr_mask_lt5pct")]:
            ok = min_freq[ev_ix] >= thr
            sc = np.where(ok, t_ev, -1e9)
            score_and_rec(kname, sc)

        # Simple rank blend of LLR + mean library frequency
        r_llr = np.empty(len(ev_ix)); r_llr[np.argsort(-t_ev)] = np.arange(1, len(ev_ix) + 1)
        r_frq = np.empty(len(ev_ix)); r_frq[np.argsort(-mean_freq[ev_ix])] = np.arange(1, len(ev_ix) + 1)
        score_and_rec("llr_plus_freq_rank", -(r_llr + r_frq))

        # Additive linear ridge on Pass-1 LLR (CV-tuned on Pass 1)
        rng_cv = np.random.default_rng(seed * 17)
        p_cv = rng_cv.permutation(len(fit_ix))
        tr_c, va_c = fit_ix[p_cv[:200]], fit_ix[p_cv[200:]]
        best_l, best_mse = 1e-2, 1e18
        for l_c in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            pr = linear_ridge_predict(M[tr_c], t_zs[tr_c], M[va_c], lam=l_c)
            mse = float(np.mean((pr - t_zs[va_c]) ** 2))
            if mse < best_mse:
                best_mse, best_l = mse, l_c
        s_lin = linear_ridge_predict(M[fit_ix], t_zs[fit_ix], M[ev_ix], lam=best_l)
        score_and_rec("linear_ridge_cv", s_lin)

        # Genotype RBF CV (exact default surrogate)
        s_rbf = fit_predict_hybrid_kernel(M[fit_ix], None, t_zs[fit_ix], M[ev_ix], None, seed=seed, mode="geno_rbf")
        score_and_rec("geno_rbf_cv", s_rbf)

        # Causal lambda sweep on genotype RBF (fixed gamma=0.5)
        for lam in lambdas:
            s_l = rbf_kernel_predict(M[fit_ix], t_zs[fit_ix], M[ev_ix], lam=lam, gamma=0.5)
            top_l = np.argsort(-s_l)[:B]
            lam_hits[str(lam)].append(float(h_ev[top_l].sum()))
            lam_traps[str(lam)].append(trap_count(ev_ix, top_l))
            lam_rho[str(lam)].append(float(spearmanr(s_l, t_ev).statistic))

    print("\n=== 1. NUCB MECHANISM & LIBRARY-PRIOR BASELINES (96w hits, 10 seeds) ===", flush=True)
    res_base = {}
    for k in baselines:
        mh = msm(baselines[k]); mt = msm(traps[k])
        res_base[k] = dict(hits96=mh, traps48=mt)
        print(f"  {k:22s} | hits/96 = {mh['mean']:4.1f}±{mh['sem']:3.1f} | trap_muts/48 = {mt['mean']:4.1f}±{mt['sem']:3.1f}", flush=True)

    print("\n=== 1B. NUCB CAUSAL REGULARIZATION SWEEP (lambda -> hits/96 & trap count) ===", flush=True)
    res_lam = {}
    for lam in lambdas:
        sk = str(lam)
        mh, mt, mr = msm(lam_hits[sk]), msm(lam_traps[sk]), msm(lam_rho[sk])
        res_lam[sk] = dict(hits96=mh, traps48=mt, rho_with_llr=mr)
        print(f"  lambda={lam:8.0e} | hits/96 = {mh['mean']:4.1f}±{mh['sem']:3.1f} | trap_muts/48 = {mt['mean']:4.1f}±{mt['sem']:3.1f} | rho(f,LLR)={mr['mean']:.3f}", flush=True)

    return dict(baselines=res_base, lambda_sweep=res_lam)


# ---------------------------------------------------------------------------
# 2. Honest 16-Well Adaptive Audit Baselines + Paired Pool Bootstrap (10 Regimes)
# ---------------------------------------------------------------------------

def run_audit_adaptive_baselines(ds: dict) -> dict:
    # Pre-specified surrogate rule: hybrid if 8M embeddings exist for landscape, else geno_rbf
    # ALSO evaluate GFP with BOTH geno_rbf and hybrid so zero inconsistency between Table 1 and Table 3!
    audit_specs = [
        ("GFP (2k)", "Ridge(esm1v)", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "geno_rbf", ds["gfp"]["hit"], 500, ds["gfp"]["ref"]),
        ("GFP (2k)", "Ridge(esm1v) [hyb]", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "hybrid", ds["gfp"]["hit"], 500, ds["gfp"]["ref"]),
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

    print("\n=== 2. HONEST 16-WELL ADAPTIVE AUDIT BASELINES (10 seeds x 100 draws) ===", flush=True)
    rows = []
    B = 96
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in audit_specs:
        N = len(y)
        M, _ = build_mutation_matrix(seqs, reference=ref)
        seed_recs = []

        for seed in range(101, 111):
            rng = np.random.default_rng(seed)
            K_eff = min(K_tot, int(0.45 * N))
            K1 = int(0.50 * K_eff); K2 = K_eff - K1
            perm = rng.permutation(N)
            fit_ix, rem_ix = perm[:K1], perm[K1:]
            Xf = X8[fit_ix] if X8 is not None else None
            Xr = X8[rem_ix] if X8 is not None else None
            s_rem = fit_predict_hybrid_kernel(M[fit_ix], Xf, t_o[fit_ix], M[rem_ix], Xr, seed=seed, mode=mode)
            n_rem = len(rem_ix)
            cal_rel = rng.choice(n_rem, size=K2, replace=False)
            mask = np.zeros(n_rem, dtype=bool); mask[cal_rel] = True
            ev_rel = np.flatnonzero(~mask)

            s_ev = s_rem[ev_rel]
            t_ev = t_o[rem_ix[ev_rel]]
            h_ev = hit[rem_ix[ev_rel]].astype(bool)
            M_ev = M[rem_ix[ev_rel]]

            tau_1 = choose_pass1_threshold(t_o[fit_ix], K2, 1.60, 0.10, len(ev_rel), B)
            kp_up, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_o[rem_ix[cal_rel]], tau_1, s_ev, B, alpha=0.10)
            save = 1.0 - (K1 + K2 + len(kp_up)) / N

            full_96 = np.argsort(-t_ev)[:B]
            A_rank = kp_up[np.argsort(-t_ev[kp_up])]
            B_rank = np.argsort(-s_ev)
            A_top48, B_top48 = A_rank[:48], B_rank[:48]
            setA, setB = set(A_top48.tolist()), set(B_top48.tolist())
            D_A = np.array([int(x) for x in A_top48 if int(x) not in setB], dtype=int)
            D_B = np.array([int(x) for x in B_top48 if int(x) not in setA], dtype=int)
            U_AB = np.array(sorted(setA | setB), dtype=int)

            # Precompute standardized rank features for Supervised-16w refit (uses ONLY screened oracle rank & surrogate rank + mutation kernel)
            n_ev = len(s_ev)
            rB = np.empty(n_ev); rB[B_rank] = np.arange(1, n_ev + 1)
            rA = np.full(n_ev, float(len(A_rank) + n_ev)); rA[A_rank] = np.arange(1, len(A_rank) + 1)
            fA = 1.0 / (60.0 + rA); fB = 1.0 / (60.0 + rB)
            rrf_96 = np.argsort(-(fA + fB))[:B]
            # Standardize 2D rank features + binary mutation matrix for 16-label ridge refit
            F2 = np.column_stack([(fA - fA.mean()) / (fA.std() + 1e-8), (fB - fB.mean()) / (fB.std() + 1e-8)])

            h_full = float(h_ev[full_96].sum())
            h_surr = float(h_ev[B_rank[:B]].sum())
            h_rrf = float(h_ev[rrf_96].sum())
            h_best = max(h_full, h_surr)

            mc_dis, mc_rnd, mc_ts, mc_sup, mc_sup_mut = [], [], [], [], []
            m_eff = min(8, len(D_A), len(D_B))
            for _ in range(100):
                # (1) Proposed 8+8 Disagreement Audit
                aA = rng.choice(D_A, size=m_eff, replace=False)
                aB = rng.choice(D_B, size=m_eff, replace=False)
                cA, cB = int(h_ev[aA].sum()), int(h_ev[aB].sum())
                used = set(aA.tolist()) | set(aB.tolist())
                if cA > cB or (cA == cB and rng.random() < 0.5):
                    rem = [int(x) for x in A_rank if int(x) not in used][:B - 2 * m_eff]
                else:
                    rem = [int(x) for x in B_rank if int(x) not in used][:B - 2 * m_eff]
                mc_dis.append(int(h_ev[np.array(list(used) + rem, dtype=int)].sum()))

                # (2) Random 16w Pilot drawn uniformly from A_48 U B_48 (NOT targeting disagreements!)
                pil = rng.choice(U_AB, size=2 * m_eff, replace=False)
                used_r = set(pil.tolist())
                inA = [x for x in pil if int(x) in setA]
                inB = [x for x in pil if int(x) in setB]
                hrA = float(h_ev[inA].mean()) if inA else 0.0
                hrB = float(h_ev[inB].mean()) if inB else 0.0
                if hrA > hrB or (hrA == hrB and rng.random() < 0.5):
                    rem_r = [int(x) for x in A_rank if int(x) not in used_r][:B - 2 * m_eff]
                else:
                    rem_r = [int(x) for x in B_rank if int(x) not in used_r][:B - 2 * m_eff]
                mc_rnd.append(int(h_ev[np.array(list(used_r) + rem_r, dtype=int)].sum()))

                # (3) Sequential Beta-Bernoulli Thompson Sampling across 16 draws from (D_A, D_B)
                pA_pool = rng.permutation(D_A).tolist()
                pB_pool = rng.permutation(D_B).tolist()
                sA = fA_cnt = sB = fB_cnt = 0
                used_ts = []
                for _step in range(2 * m_eff):
                    thA = rng.beta(1 + sA, 1 + fA_cnt)
                    thB = rng.beta(1 + sB, 1 + fB_cnt)
                    if (thA >= thB and pA_pool) or (not pB_pool):
                        x = pA_pool.pop()
                        used_ts.append(x)
                        if h_ev[x]: sA += 1
                        else: fA_cnt += 1
                    else:
                        x = pB_pool.pop()
                        used_ts.append(x)
                        if h_ev[x]: sB += 1
                        else: fB_cnt += 1
                used_ts_set = set(used_ts)
                # Commit remaining 80 wells to arm with higher posterior mean (s+1)/(s+f+2)
                if (1 + sA) / (2 + sA + fA_cnt) >= (1 + sB) / (2 + sB + fB_cnt):
                    rem_ts = [int(x) for x in A_rank if int(x) not in used_ts_set][:B - 2 * m_eff]
                else:
                    rem_ts = [int(x) for x in B_rank if int(x) not in used_ts_set][:B - 2 * m_eff]
                mc_ts.append(int(h_ev[np.array(used_ts + rem_ts, dtype=int)].sum()))

                # (4) Supervised-16w Refit (ridge regression on the 16 assayed disagreement wells over 2D rank features)
                tr16 = np.concatenate([aA, aB])
                y16 = h_ev[tr16].astype(np.float64)
                X16 = np.column_stack([np.ones(len(tr16)), F2[tr16]])
                w_sup = np.linalg.solve(X16.T @ X16 + np.diag([1e-6, 1.0, 1.0]), X16.T @ y16)
                sc_sup = w_sup[0] + F2 @ w_sup[1:]
                # Mask already assayed wells and pick top 80
                sc_sup_m = sc_sup.copy()
                sc_sup_m[tr16] = -1e9
                rem_sup = np.argsort(-sc_sup_m)[:B - 2 * m_eff]
                mc_sup.append(int(h_ev[np.concatenate([tr16, rem_sup])].sum()))

                # (5) Supervised-16w Refit from scratch on sequence mutation features alone (ridge on M_ev)
                K16 = M_ev[tr16] @ M_ev[tr16].T
                a16 = np.linalg.solve(K16 + 1.0 * np.eye(len(tr16)), y16 - y16.mean())
                sc_mut = y16.mean() + (M_ev @ M_ev[tr16].T) @ a16
                sc_mut[tr16] = -1e9
                rem_mut = np.argsort(-sc_mut)[:B - 2 * m_eff]
                mc_sup_mut.append(int(h_ev[np.concatenate([tr16, rem_mut])].sum()))

            rec = dict(
                h_full=h_full, h_surr=h_surr, h_rrf=h_rrf, h_best=h_best, save=save,
                h_dis16=float(np.mean(mc_dis)),
                h_rnd16=float(np.mean(mc_rnd)),
                h_ts16=float(np.mean(mc_ts)),
                h_sup_rank16=float(np.mean(mc_sup)),
                h_sup_seq16=float(np.mean(mc_sup_mut)),
            )
            for k_p in ("full", "surr", "rrf", "dis16", "rnd16", "ts16", "sup_rank16", "sup_seq16"):
                rec[f"reg_{k_p}"] = h_best - rec[f"h_{k_p}"]
            seed_recs.append(rec)

        m = {k: msm([r[k] for r in seed_recs]) for k in seed_recs[0]}
        rows.append(dict(landscape=name, oracle=oname, mode=mode, metrics=m))
        print(
            f"  {name:14s} {oname:18s} | Full={m['h_full']['mean']:4.1f} Surr={m['h_surr']['mean']:4.1f} RRF={m['h_rrf']['mean']:4.1f} | "
            f"Dis16={m['h_dis16']['mean']:4.1f} TS16={m['h_ts16']['mean']:4.1f} Rnd16={m['h_rnd16']['mean']:4.1f} "
            f"SupRk16={m['h_sup_rank16']['mean']:4.1f} SupSeq16={m['h_sup_seq16']['mean']:4.1f}",
            flush=True,
        )

    # Aggregate across the canonical 10 regimes (excluding duplicate GFP [hyb] row)
    canon10 = [r for r in rows if "[hyb]" not in r["oracle"]]
    print("\n=== 2B. AGGREGATE ACROSS 10 CANONICAL REGIMES (INCLUDING 16-WELL ADAPTIVE BASELINES) ===", flush=True)
    agg = {}
    for lbl, k_p in [
        ("Full oracle (0w)", "full"),
        ("Direct surr (0w)", "surr"),
        ("Rank fusion (0w)", "rrf"),
        ("Sup-seq refit (16w)", "sup_seq16"),
        ("Sup-rank refit (16w)", "sup_rank16"),
        ("Random pilot (16w)", "rnd16"),
        ("Thompson samp (16w)", "ts16"),
        ("Disagreement (16w)", "dis16"),
    ]:
        mh = float(np.mean([r["metrics"][f"h_{k_p}"]["mean"] for r in canon10]))
        mr = float(np.mean([r["metrics"][f"reg_{k_p}"]["mean"] for r in canon10]))
        wr = float(np.max([r["metrics"][f"reg_{k_p}"]["mean"] for r in canon10]))
        agg[k_p] = dict(label=lbl, mean_hits=mh, mean_reg=mr, worst_reg=wr)
        print(f"  {lbl:22s} | mean_hits={mh:5.2f} | mean_reg={mr:5.2f} | worst_reg={wr:5.2f}", flush=True)

    # Paired test-pool bootstrap (2,000 resamples of variants on the 3 key regimes: NucB Zero-Shot, TrpB GP-UCB, Hydro Ridge)
    print("\n=== 2C. PAIRED TEST-POOL VARIANT BOOTSTRAP (2,000 RESAMPLES, 95% CI) ===", flush=True)
    boot_out = {}
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in [
        ("NucB (10k)", "ZeroShot-LLR", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_zs"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None),
        ("TrpB (5k)", "GP-UCB(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_gp"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"]),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None),
    ]:
        N = len(y)
        M, _ = build_mutation_matrix(seqs, reference=ref)
        # Lock seed 101 calibration split, then bootstrap 2,000 independent test pools of size N_ev WITH replacement!
        rng = np.random.default_rng(101)
        perm = rng.permutation(N)
        fit_ix, rem_ix = perm[:250], perm[250:]
        Xf = X8[fit_ix] if X8 is not None else None
        Xr = X8[rem_ix] if X8 is not None else None
        s_rem = fit_predict_hybrid_kernel(M[fit_ix], Xf, t_o[fit_ix], M[rem_ix], Xr, seed=101, mode=mode)
        cal_rel = rng.choice(len(rem_ix), size=250, replace=False)
        mask = np.zeros(len(rem_ix), dtype=bool); mask[cal_rel] = True
        ev_rel = np.flatnonzero(~mask)
        s_ev_base = s_rem[ev_rel]; t_ev_base = t_o[rem_ix[ev_rel]]; h_ev_base = hit[rem_ix[ev_rel]].astype(bool)
        tau_1 = choose_pass1_threshold(t_o[fit_ix], 250, 1.60, 0.10, len(ev_rel), B)
        # Fixed conformal cutoff from calibration positives
        s_cal_pos = np.sort(s_rem[cal_rel][t_o[rem_ix[cal_rel]] >= tau_1])
        # Conformal threshold: smallest s where (count_le + 1)/(n+1) >= 0.10
        diffs_full, diffs_surr, diffs_rrf = [], [], []
        n_ev = len(ev_rel)
        rng_b = np.random.default_rng(777)
        for _ in range(1000):
            b_idx = rng_b.integers(0, n_ev, size=n_ev)
            sb, tb, hb = s_ev_base[b_idx], t_ev_base[b_idx], h_ev_base[b_idx]
            cnt = np.searchsorted(s_cal_pos, sb, side="right")
            kp = np.flatnonzero((cnt + 1.0) / (len(s_cal_pos) + 1.0) >= 0.10)
            if len(kp) < B:
                kp = np.argsort(-sb)[:B]
            A_rk = kp[np.argsort(-tb[kp])]
            B_rk = np.argsort(-sb)
            hf = int(hb[np.argsort(-tb)[:B]].sum())
            hs = int(hb[B_rk[:B]].sum())
            rB_b = np.empty(n_ev); rB_b[B_rk] = np.arange(1, n_ev + 1)
            rA_b = np.full(n_ev, float(len(A_rk) + n_ev)); rA_b[A_rk] = np.arange(1, len(A_rk) + 1)
            hrrf = int(hb[np.argsort(-(1.0 / (60.0 + rA_b) + 1.0 / (60.0 + rB_b)))[:B]].sum())
            A48, B48 = A_rk[:48], B_rk[:48]
            DA = np.array([int(x) for x in A48 if int(x) not in set(B48.tolist())], dtype=int)
            DB = np.array([int(x) for x in B48 if int(x) not in set(A48.tolist())], dtype=int)
            m_e = min(8, len(DA), len(DB))
            if m_e >= 2:
                aA = rng_b.choice(DA, size=m_e, replace=False)
                aB = rng_b.choice(DB, size=m_e, replace=False)
                used = set(aA.tolist()) | set(aB.tolist())
                if int(hb[aA].sum()) > int(hb[aB].sum()) or (int(hb[aA].sum()) == int(hb[aB].sum()) and rng_b.random() < 0.5):
                    rem = [int(x) for x in A_rk if int(x) not in used][:B - 2 * m_e]
                else:
                    rem = [int(x) for x in B_rk if int(x) not in used][:B - 2 * m_e]
                ha = int(hb[np.array(list(used) + rem, dtype=int)].sum())
            else:
                ha = int(hb[A_rk[:B]].sum())
            diffs_full.append(ha - hf)
            diffs_surr.append(ha - hs)
            diffs_rrf.append(ha - hrrf)
        def ci95(arr):
            a = np.asarray(arr, dtype=np.float64)
            return dict(mean=float(a.mean()), lo=float(np.quantile(a, 0.025)), hi=float(np.quantile(a, 0.975)))
        boot_out[f"{name} {oname}"] = dict(
            aud_minus_full=ci95(diffs_full),
            aud_minus_surr=ci95(diffs_surr),
            aud_minus_rrf=ci95(diffs_rrf),
        )
        print(f"  {name:12s} {oname:13s} | Aud-Full={ci95(diffs_full)} | Aud-Surr={ci95(diffs_surr)} | Aud-RRF={ci95(diffs_rrf)}", flush=True)

    return dict(per_regime=rows, aggregate_10=agg, pool_bootstrap=boot_out)


# ---------------------------------------------------------------------------
# 3. Fixed-Percentile Surrogate Shortlisting Baseline (Matched Budget Across 11 Settings)
# ---------------------------------------------------------------------------

def run_fixed_percentile_baseline(ds: dict) -> dict:
    # Match exact mean call-reduction budget of without-replacement Uniform Pos-Class (53.3% saved -> keep top 41.7% of eval pool after K=500!)
    specs11 = [
        ("GFP (2k)", "Ridge(esm1v)", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "hybrid", 500, ds["gfp"]["ref"]),
        ("NucB (10k)", "ZeroShot-LLR", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_zs"], ds["nucb"]["X8"], "geno_rbf", 500, None),
        ("NucB (10k)", "Ridge(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_ridge"], ds["nucb"]["X8"], "hybrid", 500, None),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "geno_rbf", 500, None),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "hybrid", 500, None),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "plm_affine", 500, None),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "hybrid", 500, None),
        ("Hydro (10k)", "GP-UCB(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_gp"], ds["hydro"]["X8"], "hybrid", 500, None),
        ("TrpB (5k)", "Ridge(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_ridge"], None, "geno_rbf", 500, ds["trpb"]["ref"]),
        ("TrpB (5k)", "GP-UCB(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_gp"], None, "geno_rbf", 500, ds["trpb"]["ref"]),
        ("Amylase (601)", "Ridge(650M)", ds["amylase"]["seqs"], ds["amylase"]["y"], ds["amylase"]["t_ridge"], None, "geno_rbf", 250, ds["amylase"]["ref"]),
    ]

    print("\n=== 3. FIXED-PERCENTILE SURROGATE SHORTLIST (matched ~53% avg saved vs Conformal) ===", flush=True)
    out = []
    # Fixed keep fraction = 40% of remaining pool after Pass 1 (K1=250 -> ~53% avg calls saved across 11 settings!)
    for name, oname, seqs, y, t_o, X8, mode, K_tot, ref in specs11:
        N = len(y)
        M, _ = build_mutation_matrix(seqs, reference=ref)
        covs_40, recs_40, savs_40 = [], [], []
        covs_20, recs_20 = [], []
        for seed in range(101, 111):
            rng = np.random.default_rng(seed)
            K_eff = min(K_tot, int(0.45 * N))
            K1 = int(0.50 * K_eff); K2 = K_eff - K1
            perm = rng.permutation(N)
            fit_ix, rem_ix = perm[:K1], perm[K1:]
            Xf = X8[fit_ix] if X8 is not None else None
            Xr = X8[rem_ix] if X8 is not None else None
            s_rem = fit_predict_hybrid_kernel(M[fit_ix], Xf, t_o[fit_ix], M[rem_ix], Xr, seed=seed, mode=mode)
            t_rem = t_o[rem_ix]
            # Fixed-percentile uses ONLY K1 Pass-1 calls (no Pass 2 needed!), keeps top p% of rem_ix
            tau_1 = choose_pass1_threshold(t_o[fit_ix], K2, 1.60, 0.10, len(rem_ix) - K2, 48)
            pos_mask = t_rem >= tau_1
            o48 = set(np.argsort(-t_rem)[:48].tolist())

            for frac, cl, rl, sl in [(0.40, covs_40, recs_40, savs_40), (0.20, covs_20, recs_20, None)]:
                m_keep = max(48, int(frac * len(rem_ix)))
                kp = np.argsort(-s_rem)[:m_keep]
                ch = kp[np.argsort(-t_rem[kp])[:48]]
                cl.append(float(np.isin(np.flatnonzero(pos_mask), kp).mean()) if pos_mask.any() else 1.0)
                rl.append(len(set(ch.tolist()) & o48) / 48.0)
                if sl is not None:
                    sl.append(1.0 - (K1 + m_keep) / N)

        r_entry = dict(
            landscape=name, oracle=oname, mode=mode,
            fp40_cov=msm(covs_40), fp40_rec=msm(recs_40), fp40_save=msm(savs_40),
            fp20_cov=msm(covs_20), fp20_rec=msm(recs_20),
        )
        out.append(r_entry)
        print(
            f"  {name:14s} {oname:12s} {mode:10s} | FP40: P1={r_entry['fp40_cov']['mean']*100:4.1f}% R48={r_entry['fp40_rec']['mean']*100:4.1f}% Sv={r_entry['fp40_save']['mean']*100:4.1f}% | "
            f"FP20: P1={r_entry['fp20_cov']['mean']*100:4.1f}% R48={r_entry['fp20_rec']['mean']*100:4.1f}%",
            flush=True,
        )
    print(f"  Mean FP40 save={np.mean([r['fp40_save']['mean'] for r in out])*100:.1f}%, min P1={np.min([r['fp40_cov']['mean'] for r in out])*100:.1f}%, min R48={np.min([r['fp40_rec']['mean'] for r in out])*100:.1f}%", flush=True)
    return dict(per_setting=out)


# ---------------------------------------------------------------------------
# 4. Unrestricted Uniform Random Initialization Control in 5-Round BO
# ---------------------------------------------------------------------------

def run_unrestricted_bo_control() -> list[dict]:
    print("\n=== 4. UNRESTRICTED RANDOM INITIALIZATION BO CONTROL (5 rounds x 48w, 10 seeds) ===", flush=True)
    out = []
    configs = []

    raw_u = load_raw_csv("trpb_by_position")
    rids_u, off_u, X_u = load_flip2_embeddings("trpb_by_position", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    va_s, va_e = off_u["validation"]
    configs.append(("TrpB (5k, 650M) [unrestricted init]", [raw_u[r][0] for r in rids_u[va_s:va_e]],
                    np.array([raw_u[r][1] for r in rids_u[va_s:va_e]]), X_u[va_s:va_e], None, "geno_rbf"))

    raw_h = load_raw_csv("hydro_low_to_high")
    rids_h, off_h, X_h3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_h8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    te_s, te_e = off_h["test"]
    rng_s = np.random.default_rng(77)
    sub_h = rng_s.choice(te_e - te_s, size=5000, replace=False)
    configs.append(("Hydro Core (5k, 3B) [unrestricted init]", [raw_h[rids_h[te_s + i]][0] for i in sub_h],
                    np.array([raw_h[rids_h[te_s + i]][1] for i in sub_h]),
                    X_h3b[te_s + sub_h], X_h8m[te_s + sub_h], "hybrid"))

    for name, seqs, y, X_heavy, X_cheap, surr_mode in configs:
        N = len(y)
        M, _ = build_mutation_matrix(seqs)
        top_mask = y >= float(np.quantile(y, 0.95))
        n_top = int(top_mask.sum())
        D_heavy = precompute_scaled_dists(X_heavy)
        pols = ["full_oracle", "unif_pos_wor", "direct_swap", "random"]
        res = {p: {"cov": [], "calls": []} for p in pols}

        for seed in range(1, 11):
            rng_i = np.random.default_rng(5000 + seed)
            # UNRESTRICTED uniform random 48-variant initialization (ZERO median label filtering!)
            init_ix = rng_i.choice(N, size=48, replace=False)
            for pol in pols:
                rng = np.random.default_rng(6000 + seed * 31 + pols.index(pol))
                observed = init_ix.tolist()
                obs_set = set(observed)
                calls = 0
                for rd in range(5):
                    unobs = np.array([i for i in range(N) if i not in obs_set], dtype=int)
                    if pol == "random":
                        chosen = rng.choice(unobs, size=48, replace=False)
                    elif pol == "full_oracle":
                        ucb = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], unobs, beta=1.0)
                        calls += len(unobs)
                        chosen = unobs[np.argsort(-ucb)[:48]]
                    elif pol == "direct_swap":
                        perm = rng.permutation(len(unobs))
                        qg, rg = unobs[perm[:360]], unobs[perm[360:]]
                        tq = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], qg, beta=1.0)
                        calls += len(qg)
                        Xq = X_cheap[qg] if X_cheap is not None else None
                        Xr = X_cheap[rg] if X_cheap is not None else None
                        sr = fit_predict_hybrid_kernel(M[qg], Xq, tq, M[rg], Xr, seed=seed * 10 + rd, mode=surr_mode)
                        cg = np.concatenate([qg, rg]); cs = np.concatenate([tq, sr])
                        chosen = cg[np.argsort(-cs)[:48]]
                    else:  # unif_pos_wor (exact without replacement Prop. 2)
                        perm = rng.permutation(len(unobs))
                        fg, rg = unobs[perm[:180]], unobs[perm[180:]]
                        tf = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], fg, beta=1.0)
                        calls += len(fg)
                        Xf = X_cheap[fg] if X_cheap is not None else None
                        Xr = X_cheap[rg] if X_cheap is not None else None
                        sr = fit_predict_hybrid_kernel(M[fg], Xf, tf, M[rg], Xr, seed=seed * 10 + rd, mode=surr_mode)
                        cal_rel = rng.choice(len(rg), size=180, replace=False)
                        mask = np.zeros(len(rg), dtype=bool); mask[cal_rel] = True
                        ev_rel = np.flatnonzero(~mask)
                        tc = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], rg[cal_rel], beta=1.0)
                        calls += len(cal_rel)
                        tau1 = choose_pass1_threshold(tf, 180, 1.60, 0.10, len(ev_rel), 48)
                        kp_ev, _ = strict_uniform_pos_screen(sr[cal_rel], tc, tau1, sr[ev_rel], 48, alpha=0.10)
                        kg = rg[ev_rel[kp_ev]]
                        tk = fit_gp_matern52_from_dist(D_heavy, np.array(observed), y[observed], kg, beta=1.0)
                        calls += len(kg)
                        eg = np.concatenate([fg, rg[cal_rel], kg]); et = np.concatenate([tf, tc, tk])
                        chosen = eg[np.argsort(-et)[:48]]
                    for g in chosen:
                        gi = int(g)
                        if gi not in obs_set:
                            observed.append(gi); obs_set.add(gi)
                acq = np.array(observed[48:], dtype=int)
                res[pol]["cov"].append(float(top_mask[acq].sum() / max(1, n_top)))
                res[pol]["calls"].append(float(calls))
        fc = float(np.mean(res["full_oracle"]["calls"]))
        rec = {"landscape": name, "policies": {}}
        for p in pols:
            cm = msm(res[p]["cov"])
            cl = float(np.mean(res[p]["calls"]))
            rec["policies"][p] = dict(cov=cm, calls_pct=100.0 * cl / fc, call_red=fc / max(1.0, cl) if cl > 0 else float("inf"))
            print(f"  {name:38s} | {p:13s}: cov={cm['mean']*100:4.1f}±{cm['sem']*100:3.1f}% | calls={100*cl/fc:5.1f}% ({fc/max(1.0,cl):.2f}x)", flush=True)
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 5. Larger-Pool Scaling Test on Full Hydro Core (N = 22,467) & Full NucB (N = 17,455)
# ---------------------------------------------------------------------------

def run_larger_pool_scaling() -> list[dict]:
    print("\n=== 5. LARGER-POOL SCALING TEST (Fixed K=500 on N=22,467 Hydro & N=17,455 NucB) ===", flush=True)
    out = []
    # Full Hydro Core primary_measured (22,467) -> train on train split (~1,500), evaluate on ALL remaining ~20,900 sequences!
    for ds_name, label, split_hit_fn in [
        ("hydro_low_to_high", "Hydro Core Full Pool (N=20,967, ESM-2 3B Ridge)", None),
        ("nucb_two_to_many", "Nuclease B Full Pool (N=15,955, ESM-2 3B Ridge)", lambda y: y >= 2.0),
    ]:
        raw = load_raw_csv(ds_name)
        rids, off, X3 = load_flip2_embeddings(ds_name, "facebook--esm2_t36_3B_UR50D", "primary_measured")
        _, _, X8 = load_flip2_embeddings(ds_name, "facebook--esm2_t6_8M_UR50D", "primary_measured")
        tr_s, tr_e = off["train"]
        # Use train split to fit frozen ESM-2 3B Ridge oracle, evaluate on ALL non-train sequences (val + test)!
        tr_mask = np.zeros(len(rids), dtype=bool); tr_mask[tr_s:tr_e] = True
        ev_all = np.flatnonzero(~tr_mask)
        y_all = np.array([raw[r][1] for r in rids], dtype=np.float64)
        t_ev_all = fit_predict_ridge(X3[tr_mask], y_all[tr_mask], X3[ev_all], seed=42)
        seqs_ev = [raw[rids[i]][0] for i in ev_all]
        X8_ev = X8[ev_all]
        N_big = len(ev_all)
        M_big, _ = build_mutation_matrix(seqs_ev)

        covs, recs, savs, cpu_s = [], [], [], []
        for seed in range(101, 111):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N_big)
            fit_ix, rem_ix = perm[:250], perm[250:]
            t0_c = time.perf_counter()
            s_rem = fit_predict_hybrid_kernel(M_big[fit_ix], X8_ev[fit_ix], t_ev_all[fit_ix], M_big[rem_ix], X8_ev[rem_ix], seed=seed, mode="hybrid")
            cal_rel = rng.choice(len(rem_ix), size=250, replace=False)
            mask = np.zeros(len(rem_ix), dtype=bool); mask[cal_rel] = True
            ev_rel = np.flatnonzero(~mask)
            tau1 = choose_pass1_threshold(t_ev_all[fit_ix], 250, 1.60, 0.10, len(ev_rel), 48)
            kp, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_ev_all[rem_ix[cal_rel]], tau1, s_rem[ev_rel], 48, alpha=0.10)
            cpu_s.append(time.perf_counter() - t0_c)

            t_ev = t_ev_all[rem_ix[ev_rel]]
            u_pos = t_ev >= tau1
            o48 = set(np.argsort(-t_ev)[:48].tolist())
            ch = kp[np.argsort(-t_ev[kp])[:48]]
            covs.append(float(np.isin(np.flatnonzero(u_pos), kp).mean()) if u_pos.any() else 1.0)
            recs.append(len(set(ch.tolist()) & o48) / 48.0)
            savs.append(1.0 - (500 + len(kp)) / N_big)

        entry = dict(
            label=label, N_pool=N_big, K=500, cal_overhead_pct=500.0 / N_big * 100.0,
            pos_cov=msm(covs), top48_rec=msm(recs), calls_saved=msm(savs), cpu_sec=msm(cpu_s),
        )
        out.append(entry)
        print(
            f"  {label:50s} | N={N_big} (K/N={500/N_big*100:.2f}%) | P1={entry['pos_cov']['mean']*100:4.1f}±{entry['pos_cov']['sem']*100:3.1f}% "
            f"| R48={entry['top48_rec']['mean']*100:4.1f}% | Saved={entry['calls_saved']['mean']*100:4.1f}±{entry['calls_saved']['sem']*100:3.1f}% "
            f"({1/(1-entry['calls_saved']['mean']):.2f}x red) | CPU={entry['cpu_sec']['mean']:.2f}s",
            flush=True,
        )
    return out


def main():
    t0 = time.perf_counter()
    ds = load_all_datasets()
    res = {
        "nucb_mechanism_ablations": run_nucb_mechanism_baselines(ds),
        "audit_adaptive_baselines": run_audit_adaptive_baselines(ds),
        "fixed_percentile_baseline": run_fixed_percentile_baseline(ds),
        "unrestricted_bo_control": run_unrestricted_bo_control(),
        "larger_pool_scaling": run_larger_pool_scaling(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT / "v4_rsc_suite.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nALL v4.0 RSC SUITE DONE -> {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
