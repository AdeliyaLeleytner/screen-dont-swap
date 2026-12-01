"""Clean v3 check: give Strict Uniform Positive-Class its OWN exact identifiability Pass-1
threshold (w_lo = 1.0 -> gamma_1 ~ 0.049 at K2=250, rather than borrowing Weighted's w_lo=1.60),
and compute the exact matched 10-regime 96-well audit table (with Rank Fusion, 50/50, and
2m in {4,8,16,24} budget sweep) plus strict 11-setting table and matched-recall Pareto curves.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
V2_POSTER = OUT.parent / "ml4molecules-poster-v2"
sys.path.insert(0, str(V2_POSTER))
sys.path.insert(0, str(OUT))

from killtest_phase1 import build_mutation_matrix, fit_predict_hybrid_kernel
from benchmark_mondrian import marginal_conformal_screen
from run_v3_benchmarks import (
    choose_pass1_threshold,
    load_all_datasets,
    sample_pass2_bernoulli,
    strict_uniform_pos_screen,
    strict_weighted_pos_screen,
)


def eval_11_and_pareto(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
                       hit_mask, K_total=500, k_batch=48, p_hi=0.20, q_hi=0.50,
                       alphas_pareto=None, seeds=tuple(range(101, 111)), reference=None):
    N = len(y)
    t0_m = time.perf_counter()
    M, _ = build_mutation_matrix(seqs, reference=reference)
    mut_sec = time.perf_counter() - t0_m

    alphas = alphas_pareto if alphas_pareto is not None else (0.10,)
    per_alpha = {a: [] for a in alphas}
    fit_times, screen_times = [], []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        K_eff = min(K_total, int(0.45 * N))
        K1 = int(0.50 * K_eff)
        K2 = K_eff - K1

        perm = rng.permutation(N)
        fit_ix, rem_ix = perm[:K1], perm[K1:]
        X_fit = X_cheap[fit_ix] if X_cheap is not None else None
        X_rem = X_cheap[rem_ix] if X_cheap is not None else None

        t0_f = time.perf_counter()
        s_rem = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[rem_ix], X_rem, seed=seed, mode=mode)
        fit_times.append(time.perf_counter() - t0_f)

        t_pass1 = t_oracle[fit_ix]
        t_rem = t_oracle[rem_ix]
        h_rem = hit_mask[rem_ix]
        n_rem = len(rem_ix)

        # Uniform Pass-2 draw (i.i.d. for exact Prop. 1)
        cal_u_rel = rng.choice(n_rem, size=K2, replace=True)
        cal_u_uniq = np.unique(cal_u_rel)
        mask_u = np.zeros(n_rem, dtype=bool); mask_u[cal_u_uniq] = True
        ev_u_rel = np.flatnonzero(~mask_u)
        o48_u = np.argsort(-t_rem[ev_u_rel])[:k_batch]

        # Stratified Bernoulli-mixture Pass-2 draw (exact Prop. 1 proposal Q)
        n_hi = min(n_rem - 20, max(k_batch + 20, int(p_hi * n_rem)))
        order = np.argsort(-s_rem)
        hi_pool, lo_pool = order[:n_hi], order[n_hi:]
        cal_w_rel, w_cal, w_hi, w_lo = sample_pass2_bernoulli(rng, hi_pool, lo_pool, K2, q_hi=q_hi)
        cal_w_uniq = np.unique(cal_w_rel)
        mask_w = np.zeros(n_rem, dtype=bool); mask_w[cal_w_uniq] = True
        ev_w_rel = np.flatnonzero(~mask_w)
        hi_set = np.zeros(n_rem, dtype=bool); hi_set[hi_pool] = True
        w_ev = np.where(hi_set[ev_w_rel], w_hi, w_lo)
        o48_w = np.argsort(-t_rem[ev_w_rel])[:k_batch]

        for a in alphas:
            # Each positive-class method gets its OWN exact Pass-1 identifiability threshold!
            tau_u = choose_pass1_threshold(t_pass1, K2, 1.0, a, len(ev_u_rel), k_batch)
            tau_w = choose_pass1_threshold(t_pass1, K2, w_lo, a, len(ev_w_rel), k_batch)

            kp_mr = marginal_conformal_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], s_rem[ev_u_rel], k_batch, alpha=a)
            ch_mr = kp_mr[np.argsort(-t_rem[ev_u_rel][kp_mr])[:k_batch]]
            u_pos_mask = t_rem[ev_u_rel] >= tau_u
            mr_pos_cov = float(np.isin(np.flatnonzero(u_pos_mask), kp_mr).mean()) if u_pos_mask.any() else 1.0

            t0_s = time.perf_counter()
            kp_up, m_pos_u = strict_uniform_pos_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], tau_u, s_rem[ev_u_rel], k_batch, alpha=a)
            if abs(a - 0.10) < 1e-9:
                screen_times.append(time.perf_counter() - t0_s)
            ch_up = kp_up[np.argsort(-t_rem[ev_u_rel][kp_up])[:k_batch]]
            up_pos_cov = float(np.isin(np.flatnonzero(u_pos_mask), kp_up).mean()) if u_pos_mask.any() else 1.0

            kp_wp, m_pos_w, W_pos_w = strict_weighted_pos_screen(
                s_rem[cal_w_rel], t_rem[cal_w_rel], w_cal, tau_w,
                s_rem[ev_w_rel], w_ev, k_batch, alpha=a,
            )
            ch_wp = kp_wp[np.argsort(-t_rem[ev_w_rel][kp_wp])[:k_batch]]
            w_pos_mask = t_rem[ev_w_rel] >= tau_w
            wp_pos_cov = float(np.isin(np.flatnonzero(w_pos_mask), kp_wp).mean()) if w_pos_mask.any() else 1.0

            K_u_paid = K1 + len(cal_u_uniq)
            K_w_paid = K1 + len(cal_w_uniq)

            per_alpha[a].append(dict(
                o_hits=int(h_rem[ev_u_rel][o48_u].sum()),
                mr_pos_cov=mr_pos_cov, mr_rec=len(set(ch_mr) & set(o48_u)) / k_batch,
                mr_save=1.0 - (K_u_paid + len(kp_mr)) / N, mr_hits=int(h_rem[ev_u_rel][ch_mr].sum()),
                up_pos_cov=up_pos_cov, up_rec=len(set(ch_up) & set(o48_u)) / k_batch,
                up_save=1.0 - (K_u_paid + len(kp_up)) / N, up_hits=int(h_rem[ev_u_rel][ch_up].sum()),
                up_npos=m_pos_u,
                wp_pos_cov=wp_pos_cov, wp_rec=len(set(ch_wp) & set(o48_w)) / k_batch,
                wp_save=1.0 - (K_w_paid + len(kp_wp)) / N, wp_hits=int(h_rem[ev_w_rel][ch_wp].sum()),
                wp_npos=m_pos_w,
            ))

    summary = {}
    for a, lst in per_alpha.items():
        agg = {k_: float(np.mean([x[k_] for x in lst])) for k_ in lst[0]}
        agg["up_rec_min"] = float(np.min([x["up_rec"] for x in lst]))
        agg["up_pos_cov_min"] = float(np.min([x["up_pos_cov"] for x in lst]))
        agg["wp_rec_min"] = float(np.min([x["wp_rec"] for x in lst]))
        agg["wp_pos_cov_min"] = float(np.min([x["wp_pos_cov"] for x in lst]))
        summary[str(a)] = agg

    return dict(
        landscape=name, oracle=oracle_name, mode=mode, N=N,
        mut_sec=float(mut_sec),
        fit_sec_mean=float(np.mean(fit_times)),
        fit_sec_sd=float(np.std(fit_times, ddof=1)),
        screen_ms_mean=float(np.mean(screen_times) * 1000.0) if screen_times else 0.0,
        at_010=summary["0.1"],
        **({"pareto": summary} if alphas_pareto is not None else {}),
    )


def eval_audit_uniform(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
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
        cal_rel = rng.choice(n_rem, size=K2, replace=True)
        cal_uniq = np.unique(cal_rel)
        mask = np.zeros(n_rem, dtype=bool); mask[cal_uniq] = True
        ev_rel = np.flatnonzero(~mask)

        s_ev = s_rem[ev_rel]
        t_ev = t_oracle[rem_ix[ev_rel]]
        h_ev = hit_mask[rem_ix[ev_rel]]

        tau_u = choose_pass1_threshold(t_oracle[fit_ix], K2, 1.0, 0.10, len(ev_rel), B)
        kp_up, _ = strict_uniform_pos_screen(s_rem[cal_rel], t_oracle[rem_ix[cal_rel]], tau_u, s_ev, B, alpha=0.10)
        oracle_calls_frac = (K1 + len(cal_uniq) + len(kp_up)) / N

        full_96 = np.argsort(-t_ev)[:B]
        A_rank = kp_up[np.argsort(-t_ev[kp_up])]
        B_rank = np.argsort(-s_ev)
        up_96 = A_rank[:B]
        surr_96 = B_rank[:B]

        # Fixed 50/50 interleaved allocation (0 audit wells, 1 stage)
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

        # Reciprocal rank fusion (0 audit wells, 1 stage)
        n_ev = len(s_ev)
        rB = np.empty(n_ev, dtype=np.float64); rB[B_rank] = np.arange(1, n_ev + 1, dtype=np.float64)
        rA = np.full(n_ev, float(len(A_rank) + n_ev), dtype=np.float64); rA[A_rank] = np.arange(1, len(A_rank) + 1, dtype=np.float64)
        rrf_96 = np.argsort(-(1.0 / (60.0 + rA) + 1.0 / (60.0 + rB)))[:B]

        h_full = int(h_ev[full_96].sum())
        h_up = int(h_ev[up_96].sum())
        h_surr = int(h_ev[surr_96].sum())
        h_50 = int(h_ev[split50].sum())
        h_rrf = int(h_ev[rrf_96].sum())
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
            d_diff=d_diff, save=1.0 - oracle_calls_frac,
        )
        for m in audit_ms:
            m_eff = min(m, d_diff)
            if m_eff < 2:
                h_ag, acc = float(h_up), 1.0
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
        **{k_: float(np.mean([r[k_] for r in seed_recs])) for k_ in seed_recs[0]},
        d_diff_min=int(np.min([r["d_diff"] for r in seed_recs])),
    )


def main():
    t0 = time.perf_counter()
    ds = load_all_datasets()
    alphas = (0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)

    specs11 = [
        ("GFP (2k)", "Ridge(esm1v)", ds["gfp"]["seqs"], ds["gfp"]["y"], ds["gfp"]["t_esm1v"], ds["gfp"]["X8"], "hybrid", ds["gfp"]["hit"], 500, ds["gfp"]["ref"], True),
        ("NucB (10k)", "ZeroShot-LLR", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_zs"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None, True),
        ("NucB (10k)", "Ridge(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_ridge"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None, False),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "geno_rbf", ds["nucb"]["hit"], 500, None, False),
        ("NucB (10k)", "GP-UCB(3B)", ds["nucb"]["seqs"], ds["nucb"]["y"], ds["nucb"]["t_gp"], ds["nucb"]["X8"], "hybrid", ds["nucb"]["hit"], 500, None, True),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "plm_affine", ds["hydro"]["hit"], 500, None, True),
        ("Hydro (10k)", "Ridge(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_ridge"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None, True),
        ("Hydro (10k)", "GP-UCB(3B)", ds["hydro"]["seqs"], ds["hydro"]["y"], ds["hydro"]["t_gp"], ds["hydro"]["X8"], "hybrid", ds["hydro"]["hit"], 500, None, False),
        ("TrpB (5k)", "Ridge(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_ridge"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"], False),
        ("TrpB (5k)", "GP-UCB(650M)", ds["trpb"]["seqs"], ds["trpb"]["y"], ds["trpb"]["t_gp"], None, "geno_rbf", ds["trpb"]["hit"], 500, ds["trpb"]["ref"], True),
        ("Amylase (601)", "Ridge(650M)", ds["amylase"]["seqs"], ds["amylase"]["y"], ds["amylase"]["t_ridge"], None, "geno_rbf", ds["amylase"]["hit"], 250, ds["amylase"]["ref"], False),
    ]

    print("=== STRICT CONFORMAL (each method with its own Pass-1 identifiability tau_1) ===", flush=True)
    rows11 = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref, do_p in specs11:
        r = eval_11_and_pareto(name, oname, seqs, y, t_o, X8, mode, hit, K_total=K_tot,
                               alphas_pareto=alphas if do_p else None, reference=ref)
        rows11.append(r)
        a = r["at_010"]
        print(f"  {name:14s} {oname:13s} {mode:10s} | Prop1: MR={a['mr_pos_cov']*100:4.1f}% UP={a['up_pos_cov']*100:4.1f}% WP={a['wp_pos_cov']*100:4.1f}% | Top48: MR={a['mr_rec']*100:4.1f}% UP={a['up_rec']*100:4.1f}% WP={a['wp_rec']*100:4.1f}% | Save: UP={a['up_save']*100:4.1f}% WP={a['wp_save']*100:4.1f}% | fit={r['fit_sec_mean']*1000:4.0f}ms", flush=True)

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
    print("\n=== 96-WELL AUDIT (Strict Uniform Pos-Class default) ===", flush=True)
    arows = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in audit_specs:
        r = eval_audit_uniform(name, oname, seqs, y, t_o, X8, mode, hit, K_total=K_tot, reference=ref)
        arows.append(r)
        print(f"  {name:14s} {oname:13s} | Full={r['h_full']:4.1f} Surr={r['h_surr']:4.1f} 50/50={r['h_50']:4.1f} RRF={r['h_rrf']:4.1f} | Aud4={r['h_aud_4']:4.1f} Aud8={r['h_aud_8']:4.1f} Aud16={r['h_aud_16']:4.1f} Aud24={r['h_aud_24']:4.1f} | acc16={r['acc_aud_16']*100:4.1f}% save={r['save']*100:4.1f}%", flush=True)

    print("\n=== AGGREGATE 10-REGIME SUMMARY ===")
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
        print(f"  {lbl:12s} | hits={np.mean([r[hk] for r in arows]):5.2f} | mean_reg={np.mean([r[rk] for r in arows]):5.2f} | worst_reg={np.max([r[rk] for r in arows]):5.2f}")
    print(f"  Mean calls saved: {np.mean([r['save'] for r in arows])*100:.1f}%, Mean acc16: {np.mean([r['acc_aud_16'] for r in arows])*100:.1f}%")

    out = dict(
        strict_conformal_11=rows11,
        audit_baselines_10=arows,
        gp_cached_timings_sec=dict(nucb_10k=ds["nucb"]["gp_sec"], trpb_5k=ds["trpb"]["gp_sec"]),
    )
    (OUT / "v3_final_benchmarks.json").write_text(json.dumps(out, indent=2))
    print(f"SAVED v3_final_benchmarks.json in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
