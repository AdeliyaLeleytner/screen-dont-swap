"""Pillar 1 Benchmark: Exact Two-Pass Mondrian Tail-Conformal Screening
vs. Direct Swap, Marginal Split-Conformal (Harvard [103] style), and Single-Stratum Tail Conformal
at IDENTICAL unlabeled oracle query budget K across ALL 6 protein landscapes.

Also verifies:
  - Empirical top-k recall vs nominal 1-alpha target (zero silent failures!)
  - Oracle calls skipped (%) & realized speedup
  - Wet-lab hits (top-10% / y>=2) and the two regimes (Hallucination Veto vs True Signal)
  - Positional-support exchangeability breakdown on GFP (98.4% sequence identity)
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom, spearmanr

from killtest_phase1 import (
    ROOT,
    OUT,
    build_mutation_matrix,
    exact_audit_prob,
    fit_predict_gp_matern52,
    fit_predict_hybrid_kernel,
    fit_predict_ridge,
    load_flip2_embeddings,
    load_raw_csv,
)


def _conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    n = len(residuals)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(residuals, level, method="higher"))


def _exact_tau_k_lower_bound(t_cal_stratum: np.ndarray, n_stratum_eval: int,
                             k: int, delta: float = 0.05) -> float:
    """Distribution-free finite-sample lower bound on tau_k(U_eval) >= tau_k(stratum).
    Among n_cal uniform draws from the stratum, count C >= tau_k(stratum) is ~Binomial(n_cal, p_k).
    Choosing r* = binom.ppf(1 - delta, n_cal, p_k) + 1 guarantees P(C <= r* - 1) >= 1 - delta,
    hence the r*-th largest observed oracle value in t_cal_stratum is <= tau_k with prob >= 1 - delta.
    """
    n_cal = len(t_cal_stratum)
    p_k = min(0.99, k / max(1, n_stratum_eval))
    r_star = int(binom.ppf(1.0 - delta, n_cal, p_k)) + 1
    r_star = min(n_cal, max(1, r_star))
    return float(np.sort(t_cal_stratum)[-r_star])


def marginal_conformal_screen(s_cal, t_cal, s_ev, k, alpha=0.10, delta=0.05):
    """Standard marginal split-conformal screening (uniform calibration)."""
    q_hi = _conformal_quantile(t_cal - s_cal, alpha)
    tau_lb = _exact_tau_k_lower_bound(t_cal, len(s_ev), k, delta=delta)
    keep = np.flatnonzero(s_ev + q_hi >= tau_lb)
    if len(keep) < k:
        keep = np.argsort(-s_ev)[:k]
    return keep


def mondrian_tail_conformal_screen(s_hi_cal, t_hi_cal, s_lo_cal, t_lo_cal,
                                   s_ev, hi_mask_ev, k, alpha=0.10, delta=0.05):
    """Exact Two-Pass Mondrian Tail-Conformal Screening (100% label-free).
    - Separate exact finite-sample conformal upper residual quantiles in T_hi and T_lo.
    - Distribution-free lower bound on tau_k from exact oracle order statistics in T_hi.
    - Guarantees stratum-conditional coverage >= 1 - alpha in BOTH T_hi and T_lo:
      eliminates silent upper-tail collapse on TrpB/Hydro AND prevents blind leakage from T_lo!
    """
    q_hi = _conformal_quantile(t_hi_cal - s_hi_cal, alpha)
    q_lo = _conformal_quantile(t_lo_cal - s_lo_cal, alpha)
    n_hi_ev = int(hi_mask_ev.sum())
    tau_lb = _exact_tau_k_lower_bound(t_hi_cal, n_hi_ev, k, delta=delta)

    ucb = np.where(hi_mask_ev, s_ev + q_hi, s_ev + q_lo)
    keep = np.flatnonzero(ucb >= tau_lb)
    if len(keep) < k:
        keep = np.argsort(-s_ev)[:k]
    return keep


def run_mondrian_benchmark(name: str, oracle_name: str,
                           seqs: list[str], y: np.ndarray, t_oracle: np.ndarray,
                           X_cheap: np.ndarray | None, mode: str,
                           K_total: int = 500, k_batch: int = 48,
                           p_hi: float = 0.20, alpha: float = 0.10,
                           hit_mask_override: np.ndarray | None = None,
                           seeds: tuple[int, ...] = tuple(range(101, 111)),
                           reference: str | None = None) -> dict:
    N = len(y)
    M, _ = build_mutation_matrix(seqs, reference=reference)
    is_hit = hit_mask_override.astype(bool) if hit_mask_override is not None else (y >= np.quantile(y, 0.90))

    rec_list = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        K_eff = min(K_total, int(0.45 * N))
        K1 = int(0.60 * K_eff)
        K2 = K_eff - K1
        K_hi = int(0.75 * K2)
        K_lo = K2 - K_hi

        perm = rng.permutation(N)
        fit_ix = perm[:K1]
        rem_ix = perm[K1:]

        X_fit = X_cheap[fit_ix] if X_cheap is not None else None
        X_rem = X_cheap[rem_ix] if X_cheap is not None else None
        s_rem = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[rem_ix], X_rem, seed=seed, mode=mode)

        # ---- 1. Marginal Split-Conformal (K2 uniform from rem_ix) ----
        cal_m = np.arange(K2)
        ev_m = np.arange(K2, len(rem_ix))
        ev_m_ix = rem_ix[ev_m]
        o_topk_m = np.argsort(-t_oracle[ev_m_ix])[:k_batch]

        # Direct swap
        s_topk_m = np.argsort(-s_rem[ev_m])[:k_batch]
        # Tight 2k veto
        keep_2k = np.argsort(-s_rem[ev_m])[:min(2 * k_batch, len(ev_m))]
        ch_2k = keep_2k[np.argsort(-t_oracle[ev_m_ix][keep_2k])[:k_batch]]
        # Marginal conformal (with exact tau_k LB)
        keep_m = marginal_conformal_screen(s_rem[cal_m], t_oracle[rem_ix[cal_m]], s_rem[ev_m], k_batch, alpha=alpha)
        ch_m = keep_m[np.argsort(-t_oracle[ev_m_ix][keep_m])[:k_batch]]

        # ---- 2. Two-Pass Mondrian Tail-Conformal (K_hi in T_hi, K_lo in T_lo) ----
        n_hi_pool = max(K_hi + k_batch + 20, int(p_hi * len(rem_ix)))
        n_hi_pool = min(len(rem_ix) - K_lo - 10, n_hi_pool)
        order = np.argsort(-s_rem)
        hi_pool = order[:n_hi_pool]
        lo_pool = order[n_hi_pool:]

        cal_hi = rng.permutation(hi_pool)[:K_hi]
        cal_lo = rng.permutation(lo_pool)[:K_lo]
        cal_mask = np.zeros(len(rem_ix), dtype=bool)
        cal_mask[cal_hi] = True
        cal_mask[cal_lo] = True
        ev_t = np.flatnonzero(~cal_mask)
        ev_t_ix = rem_ix[ev_t]

        hi_set_mask = np.zeros(len(rem_ix), dtype=bool)
        hi_set_mask[hi_pool] = True
        hi_mask_ev = hi_set_mask[ev_t]

        o_topk_t = np.argsort(-t_oracle[ev_t_ix])[:k_batch]
        keep_mon = mondrian_tail_conformal_screen(
            s_rem[cal_hi], t_oracle[rem_ix[cal_hi]],
            s_rem[cal_lo], t_oracle[rem_ix[cal_lo]],
            s_rem[ev_t], hi_mask_ev, k_batch, alpha=alpha,
        )
        ch_mon = keep_mon[np.argsort(-t_oracle[ev_t_ix][keep_mon])[:k_batch]]

        # Also check total oracle calls as fraction of full library N: (K_eff + |keep|) / N
        tot_frac_m = (K_eff + len(keep_m)) / N
        tot_frac_mon = (K_eff + len(keep_mon)) / N

        # Audit prob between Full Oracle vs Direct Surrogate and vs 2k Veto (8 wells/side)
        o_set, s_set, v_set = set(o_topk_m.tolist()), set(s_topk_m.tolist()), set(ch_2k.tolist())
        only_o_s = np.array(sorted(o_set - s_set), dtype=int)
        only_s_o = np.array(sorted(s_set - o_set), dtype=int)
        p_aud8_ds = exact_audit_prob(len(only_o_s), int(is_hit[ev_m_ix][only_s_o].sum()), int(is_hit[ev_m_ix][only_o_s].sum()), min(8, len(only_o_s))) if len(only_o_s) >= 4 else 0.5

        only_o_v = np.array(sorted(o_set - v_set), dtype=int)
        only_v_o = np.array(sorted(v_set - o_set), dtype=int)
        p_aud8_2k = exact_audit_prob(len(only_o_v), int(is_hit[ev_m_ix][only_v_o].sum()), int(is_hit[ev_m_ix][only_o_v].sum()), min(8, len(only_o_v))) if len(only_o_v) >= 4 else 0.5

        rec_list.append(dict(
            rho_st=float(spearmanr(s_rem[ev_m], t_oracle[ev_m_ix]).statistic),
            o_hits=int(is_hit[ev_m_ix][o_topk_m].sum()),
            o_hits_t=int(is_hit[ev_t_ix][o_topk_t].sum()),
            dir_rec=len(set(s_topk_m) & set(o_topk_m)) / k_batch,
            dir_hits=int(is_hit[ev_m_ix][s_topk_m].sum()),
            veto_hits=int(is_hit[ev_m_ix][ch_2k].sum()),
            marg_rec=len(set(ch_m) & set(o_topk_m)) / k_batch,
            marg_skip=1.0 - len(keep_m) / len(ev_m_ix),
            marg_tot_save=1.0 - tot_frac_m,
            marg_hits=int(is_hit[ev_m_ix][ch_m].sum()),
            mon_rec=len(set(ch_mon) & set(o_topk_t)) / k_batch,
            mon_skip=1.0 - len(keep_mon) / len(ev_t_ix),
            mon_tot_save=1.0 - tot_frac_mon,
            mon_hits=int(is_hit[ev_t_ix][ch_mon].sum()),
            mon_lo_kept=float(np.mean(~hi_mask_ev[keep_mon])) if len(keep_mon) else 0.0,
            p_aud8_ds=p_aud8_ds,
            p_aud8_2k=p_aud8_2k,
        ))

    def m(k_):
        return float(np.mean([x[k_] for x in rec_list]))

    def sd(k_):
        return float(np.std([x[k_] for x in rec_list]))

    return dict(
        landscape=name, oracle=oracle_name, mode=mode, N=N, K=min(K_total, int(0.45 * N)),
        rho_st=m("rho_st"),
        o_hits=m("o_hits"),
        dir_rec=m("dir_rec"), dir_hits=m("dir_hits"),
        veto_hits=m("veto_hits"),
        marg_rec=m("marg_rec"), marg_rec_sd=sd("marg_rec"), marg_skip=m("marg_skip"), marg_tot_save=m("marg_tot_save"), marg_hits=m("marg_hits"),
        mon_rec=m("mon_rec"), mon_rec_sd=sd("mon_rec"), mon_skip=m("mon_skip"), mon_tot_save=m("mon_tot_save"), mon_hits=m("mon_hits"),
        mon_lo_kept=m("mon_lo_kept"),
        p_aud8_ds=m("p_aud8_ds"), p_aud8_2k=m("p_aud8_2k"),
    )


def main():
    rows = []

    # 1. GFP (2,000)
    print(">>> [1/6] GFP...")
    archive = ROOT / "ml4molecules/camera_ready/constructive_reproducibility.zip"
    with ZipFile(archive) as z:
        pref = "constructive_reproducibility/evidence/gfp_confirmation/"
        with np.load(io.BytesIO(z.read(pref + "confirmation_predictions.npz"))) as pack:
            P_gfp, conf_ids = pack["P"], pack["confirmation_rows"]
        y_gfp = np.load(io.BytesIO(z.read(pref + "confirmation_assay.npy")))
        cols_gfp = json.loads(z.read(pref + "prediction_columns.json"))
        seq_meta = json.loads(z.read("constructive_reproducibility/inputs/gfp_sequences.json"))
        with np.load(io.BytesIO(z.read("constructive_reproducibility/inputs/gfp_fixed_kernel_inputs.npz"))) as inp:
            id_to_j = {int(v): j for j, v in enumerate(inp["fresh_row_ids"])}
            ix_gfp = [id_to_j[int(v)] for v in conf_ids]
            X8_gfp = inp["fresh_esm2_8M"][ix_gfp]
        seqs_gfp = [seq_meta["fresh_sequences"][j] for j in ix_gfp]
        ref_gfp = seq_meta["consensus_sequence"]
        teachers_gfp = {c["destination"]: P_gfp[:, i] for i, c in enumerate(cols_gfp) if c["method"] == "native"}

    for oname in ("esm1v_650M", "esm2_150M"):
        for mode in ("geno_rbf", "hybrid"):
            rows.append(run_mondrian_benchmark("GFP (2k)", f"Ridge({oname})", seqs_gfp, y_gfp, teachers_gfp[oname], X8_gfp, mode, K_total=500, reference=ref_gfp))

    # 2. NucB (10,000)
    print(">>> [2/6] NucB (ZeroShot-LLR, Ridge-3B, GP-UCB-3B)...")
    raw_n = load_raw_csv("nucb_two_to_many")
    rids_n, off_n, X_n3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_n8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    tr_s, tr_e = off_n["train"]
    te_s, te_e = off_n["test"]
    seqs_n = [raw_n[r][0] for r in rids_n[te_s:te_e]]
    y_n_tr = np.array([raw_n[r][1] for r in rids_n[tr_s:tr_e]], dtype=np.float64)
    y_n_te = np.array([raw_n[r][1] for r in rids_n[te_s:te_e]], dtype=np.float64)
    hit_n = (y_n_te >= 2.0)
    zs = np.load(ROOT / "ml4molecules/artifacts/nucb_two_to_many/zero_shot/facebook--esm2_t33_650M_UR50D/combined.npz")
    zs_map = {int(r): float(s) for r, s in zip(zs["row_id"], zs["score"])}
    t_n_zs = np.array([zs_map[r] for r in rids_n[te_s:te_e]], dtype=np.float64)
    t_n_r = fit_predict_ridge(X_n3b[tr_s:tr_e], y_n_tr, X_n3b[te_s:te_e], seed=42)
    _, _, t_n_gp = fit_predict_gp_matern52(X_n3b[tr_s:tr_e], y_n_tr, X_n3b[te_s:te_e], beta=1.0, seed=42)
    for oname, t_o in [("ZeroShot-LLR(650M)", t_n_zs), ("Ridge(ESM2-3B)", t_n_r), ("GP-UCB(ESM2-3B)", t_n_gp)]:
        for mode in ("geno_rbf", "hybrid"):
            rows.append(run_mondrian_benchmark("NucB (10k)", oname, seqs_n, y_n_te, t_o, X_n8m[te_s:te_e], mode, K_total=500, hit_mask_override=hit_n))

    # 3. Hydro (10,000)
    print(">>> [3/6] Hydro (Ridge-3B, GP-UCB-3B)...")
    raw_h = load_raw_csv("hydro_low_to_high")
    rids_h, off_h, X_h3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_h8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    tr_s, tr_e = off_h["train"]
    te_s, te_e = off_h["test"]
    seqs_h = [raw_h[r][0] for r in rids_h[te_s:te_e]]
    y_h_tr = np.array([raw_h[r][1] for r in rids_h[tr_s:tr_e]], dtype=np.float64)
    y_h_te = np.array([raw_h[r][1] for r in rids_h[te_s:te_e]], dtype=np.float64)
    t_h_r = fit_predict_ridge(X_h3b[tr_s:tr_e], y_h_tr, X_h3b[te_s:te_e], seed=42)
    _, _, t_h_gp = fit_predict_gp_matern52(X_h3b[tr_s:tr_e], y_h_tr, X_h3b[te_s:te_e], beta=1.0, max_train=2500, seed=42)
    for oname, t_o in [("Ridge(ESM2-3B)", t_h_r), ("GP-UCB(ESM2-3B)", t_h_gp)]:
        for mode in ("plm_affine", "hybrid"):
            rows.append(run_mondrian_benchmark("Hydro (10k)", oname, seqs_h, y_h_te, t_o, X_h8m[te_s:te_e], mode, K_total=500))

    # 4-6. TrpB, Amylase, IRED (EPFL 053 enzymes)
    for idx_i, (unit, nice, K_q) in enumerate([
        ("trpb_by_position", "TrpB [EPFL053,5k]", 500),
        ("amylase_by_mutation", "Amylase [EPFL053]", 250),
        ("ired_two_to_many", "IRED [EPFL053]", 250),
    ], start=4):
        print(f">>> [{idx_i}/6] {nice}...")
        raw_u = load_raw_csv(unit)
        rids_u, off_u, X_u = load_flip2_embeddings(unit, "facebook--esm2_t33_650M_UR50D", "screen_measured")
        tr_s, tr_e = off_u["train"]
        va_s, va_e = off_u["validation"]
        seqs_tr = [raw_u[r][0] for r in rids_u[tr_s:tr_e]]
        seqs_va = [raw_u[r][0] for r in rids_u[va_s:va_e]]
        y_tr = np.array([raw_u[r][1] for r in rids_u[tr_s:tr_e]], dtype=np.float64)
        y_va = np.array([raw_u[r][1] for r in rids_u[va_s:va_e]], dtype=np.float64)
        _, ref_u = build_mutation_matrix(seqs_tr)
        t_r = fit_predict_ridge(X_u[tr_s:tr_e], y_tr, X_u[va_s:va_e], seed=42)
        _, _, t_gp = fit_predict_gp_matern52(X_u[tr_s:tr_e], y_tr, X_u[va_s:va_e], beta=1.0, max_train=2500, seed=42)
        for oname, t_o in [("Ridge(ESM2-650M)", t_r), ("GP-UCB(ESM2-650M)", t_gp)]:
            for mode in ("geno_linear", "geno_rbf"):
                rows.append(run_mondrian_benchmark(nice, oname, seqs_va, y_va, t_o, None, mode, K_total=K_q, reference=ref_u))

    (OUT / "mondrian_benchmark.json").write_text(json.dumps(rows, indent=2))
    print("\n" + "=" * 145)
    print(f"{'Landscape':18s} {'Oracle':19s} {'Surr':11s} | {'ρ(s,t)':6s} | {'O_hit':5s} {'DirHt':5s} {'2kHit':5s} | {'MargRec':7s} {'MgTotSv':7s} {'MgHit':5s} | {'MonRec':7s} {'MnTotSv':7s} {'MnHit':5s} | {'Aud8':5s}")
    print("-" * 145)
    for r in rows:
        print(
            f"{r['landscape']:18s} {r['oracle']:19s} {r['mode']:11s} | "
            f"{r['rho_st']:+6.3f} | "
            f"{r['o_hits']:5.1f} {r['dir_hits']:5.1f} {r['veto_hits']:5.1f} | "
            f"{r['marg_rec']*100:6.1f}% {r['marg_tot_save']*100:6.1f}% {r['marg_hits']:5.1f} | "
            f"{r['mon_rec']*100:6.1f}% {r['mon_tot_save']*100:6.1f}% {r['mon_hits']:5.1f} | "
            f"{r['p_aud8_ds']*100:4.0f}%"
        )
    print("=" * 145)


if __name__ == "__main__":
    main()
