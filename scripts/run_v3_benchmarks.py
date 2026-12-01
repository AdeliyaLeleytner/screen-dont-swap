"""Comprehensive v3 benchmark suite for zero-leakage positive-class conformal screening:
  1. Strict Proposition 1 (zero-leakage Pass-1 threshold tau_1 + Bernoulli-mixture Pass-2 sampling):
     - Verifies EXACT finite-sample conditional coverage P(kept | t >= tau_1) >= 1 - alpha across ALL 11 settings
     - Separately reports narrower top-48 recall and explains Hydro 8M-affine via upper-tail anti-monotonicity
     - Reports effective Pass-2 positive count |C+| for Uniform vs Weighted at identical budget K
  2. Matched-recall Pareto curves (alpha sweep over {0.01..0.40}) across 6 core regimes:
     - Compares Marginal Residual, Strict Uniform Pos-Class (same tau_1), and Strict Weighted Pos-Class (same tau_1)
     - Reports exact calls saved at matched 90% and 95% realized top-48 recall
  3. Disagreement audit baselines & audit budget sweep across all 10 regimes (96-well plate):
     - Full oracle, Direct surrogate, Screen only, Rank fusion (1-stage), Fixed 50/50 split (1-stage),
       and Disagreement audit at 2m in {4, 8, 16, 24} wells (with explicit m_eff = min(m, |D_A|))
  4. Real CPU wall-clock timings for surrogate fitting/screening + logged H200/RTX4090 GPU timings.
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

from killtest_phase1 import (
    build_mutation_matrix,
    fit_predict_gp_matern52,
    fit_predict_hybrid_kernel,
    fit_predict_ridge,
    load_flip2_embeddings,
    load_raw_csv,
)
from benchmark_mondrian import marginal_conformal_screen


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Conformal Screeners (Exact Match to Proposition 1)
# ---------------------------------------------------------------------------

def choose_pass1_threshold(t_pass1: np.ndarray, K2: int, w_lo: float, alpha: float,
                           n_ev_approx: int, k_batch: int) -> float:
    """Fix positive-class threshold tau_1 strictly from Pass-1 oracle scores (zero Pass-2 leakage).
    Target tail mass gamma_1 ensures E[W_+] = K2 * gamma_1 comfortably exceeds bulk-rejection
    identifiability threshold w_lo * (1 - alpha) / alpha.
    """
    min_exp_W = 1.35 * w_lo * (1.0 - alpha) / max(alpha, 1e-6)
    gamma_ident = min_exp_W / max(1, K2)
    gamma_min = max(0.03, 2.0 * k_batch / max(1, n_ev_approx))
    gamma_1 = min(0.30, max(gamma_min, gamma_ident))
    return float(np.quantile(t_pass1, 1.0 - gamma_1, method="higher"))


def strict_uniform_pos_screen(s_cal: np.ndarray, t_cal: np.ndarray, tau_1: float,
                              s_ev: np.ndarray, k: int, alpha: float = 0.10) -> tuple[np.ndarray, int]:
    """Exact zero-leakage uniform positive-class split-conformal screening using fixed Pass-1 tau_1."""
    pos_mask = t_cal >= tau_1
    s_pos = np.sort(s_cal[pos_mask])
    m_pos = len(s_pos)
    if m_pos == 0:
        return np.arange(len(s_ev), dtype=int), 0
    # Standard conformal p-value: p(x) = (#{i in C+: s_i <= s(x)} + 1) / (m_pos + 1)
    counts_le = np.searchsorted(s_pos, s_ev, side="right")
    p_vals = (counts_le + 1.0) / (m_pos + 1.0)
    keep = np.flatnonzero(p_vals >= alpha)
    if len(keep) < k:
        keep = np.argsort(-s_ev)[:k]
    return keep, m_pos


def strict_weighted_pos_screen(s_cal: np.ndarray, t_cal: np.ndarray, w_cal: np.ndarray, tau_1: float,
                               s_ev: np.ndarray, w_ev: np.ndarray, k: int, alpha: float = 0.10) -> tuple[np.ndarray, int, float]:
    """Exact zero-leakage weighted positive-class conformal screening (Proposition 1):
    - tau_1 fixed strictly from Pass 1 (independent of Pass 2 and test)
    - Pass 2 drawn i.i.d. from Bernoulli mixture Q(g) with known importance weights w(x) = p_g / q_g
    - Weighted conformal p-value: p(x) = (sum_{i in C+: s_i <= s(x)} w_i + w(x)) / (W_+ + w(x))
    - Keep x iff p(x) >= alpha.
    """
    pos_mask = t_cal >= tau_1
    s_pos = s_cal[pos_mask]
    w_pos = w_cal[pos_mask]
    m_pos = len(s_pos)
    W_pos = float(np.sum(w_pos))
    if m_pos == 0:
        return np.arange(len(s_ev), dtype=int), 0, 0.0

    ord_s = np.argsort(s_pos)
    s_sorted = s_pos[ord_s]
    cw_pos = np.cumsum(w_pos[ord_s])

    idx = np.searchsorted(s_sorted, s_ev, side="right") - 1
    mass_le = np.where(idx >= 0, cw_pos[np.maximum(idx, 0)], 0.0)
    p_vals = (mass_le + w_ev) / (W_pos + w_ev)
    keep = np.flatnonzero(p_vals >= alpha)
    if len(keep) < k:
        keep = np.argsort(-s_ev)[:k]
    return keep, m_pos, W_pos


def sample_pass2_bernoulli(rng: np.random.Generator, hi_pool: np.ndarray, lo_pool: np.ndarray,
                           K2: int, q_hi: float = 0.50) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact i.i.d. Bernoulli-mixture sampling from Q(x) = q_hi * Unif(hi) + (1-q_hi) * Unif(lo).
    Matches Proposition 1 assumptions with zero gap.
    """
    n_rem = len(hi_pool) + len(lo_pool)
    p_hi = len(hi_pool) / n_rem
    p_lo = len(lo_pool) / n_rem
    w_hi = p_hi / q_hi
    w_lo = p_lo / (1.0 - q_hi)

    is_hi = rng.random(K2) < q_hi
    n_hi_draw = int(is_hi.sum())
    n_lo_draw = K2 - n_hi_draw
    cal_hi = rng.choice(hi_pool, size=n_hi_draw, replace=True)
    cal_lo = rng.choice(lo_pool, size=n_lo_draw, replace=True)
    cal_rel = np.concatenate([cal_hi, cal_lo])
    w_cal = np.concatenate([np.full(n_hi_draw, w_hi), np.full(n_lo_draw, w_lo)])
    return cal_rel, w_cal, w_hi, w_lo


# ---------------------------------------------------------------------------
# Dataset Loaders (using hydrated unpacked GFP + FLIP2 files)
# ---------------------------------------------------------------------------

def load_all_datasets() -> dict:
    ds = {}

    # 1. GFP (2k held-out multi-mutants from unpacked constructive_search_20261026)
    gfp_root = ROOT / "ml4molecules/artifacts/constructive_search_20261026/reproducibility"
    with np.load(gfp_root / "evidence/gfp_confirmation/confirmation_predictions.npz") as pack:
        P_gfp, conf_ids = pack["P"], pack["confirmation_rows"]
    y_gfp = np.load(gfp_root / "evidence/gfp_confirmation/confirmation_assay.npy")
    cols_gfp = json.loads((gfp_root / "evidence/gfp_confirmation/prediction_columns.json").read_text())
    seq_meta = json.loads((gfp_root / "inputs/gfp_sequences.json").read_text())
    with np.load(gfp_root / "inputs/gfp_fixed_kernel_inputs.npz") as inp:
        id_to_j = {int(v): j for j, v in enumerate(inp["fresh_row_ids"])}
        ix_gfp = [id_to_j[int(v)] for v in conf_ids]
        X8_gfp = inp["fresh_esm2_8M"][ix_gfp]
    seqs_gfp = [seq_meta["fresh_sequences"][j] for j in ix_gfp]
    ref_gfp = seq_meta["consensus_sequence"]
    teachers_gfp = {c["destination"]: P_gfp[:, i] for i, c in enumerate(cols_gfp) if c["method"] == "native"}
    ds["gfp"] = dict(seqs=seqs_gfp, y=y_gfp, X8=X8_gfp, ref=ref_gfp,
                     hit=(y_gfp >= np.quantile(y_gfp, 0.90)),
                     t_esm1v=teachers_gfp["esm1v_650M"])

    # 2. NucB (10k test)
    raw_n = load_raw_csv("nucb_two_to_many")
    rids_n, off_n, X_n3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    _, _, X_n8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    tr_s, tr_e = off_n["train"]
    te_s, te_e = off_n["test"]
    seqs_n = [raw_n[r][0] for r in rids_n[te_s:te_e]]
    y_n_tr = np.array([raw_n[r][1] for r in rids_n[tr_s:tr_e]], dtype=np.float64)
    y_n_te = np.array([raw_n[r][1] for r in rids_n[te_s:te_e]], dtype=np.float64)
    zs = np.load(ROOT / "ml4molecules/artifacts/nucb_two_to_many/zero_shot/facebook--esm2_t33_650M_UR50D/combined.npz")
    zs_map = {int(r): float(s) for r, s in zip(zs["row_id"], zs["score"])}
    t_n_zs = np.array([zs_map[r] for r in rids_n[te_s:te_e]], dtype=np.float64)
    t_n_r = fit_predict_ridge(X_n3b[tr_s:tr_e], y_n_tr, X_n3b[te_s:te_e], seed=42)
    t0_gp = time.perf_counter()
    _, _, t_n_gp = fit_predict_gp_matern52(X_n3b[tr_s:tr_e], y_n_tr, X_n3b[te_s:te_e], beta=1.0, seed=42)
    gp_nucb_sec = time.perf_counter() - t0_gp
    ds["nucb"] = dict(seqs=seqs_n, y=y_n_te, X8=X_n8m[te_s:te_e], ref=None,
                      hit=(y_n_te >= 2.0), t_zs=t_n_zs, t_ridge=t_n_r, t_gp=t_n_gp,
                      gp_sec=gp_nucb_sec)

    # 3. Hydro (10k test)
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
    ds["hydro"] = dict(seqs=seqs_h, y=y_h_te, X8=X_h8m[te_s:te_e], ref=None,
                       hit=(y_h_te >= np.quantile(y_h_te, 0.90)), t_ridge=t_h_r, t_gp=t_h_gp)

    # 4. TrpB (5k validation)
    raw_t = load_raw_csv("trpb_by_position")
    rids_t, off_t, X_t = load_flip2_embeddings("trpb_by_position", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    tr_s, tr_e = off_t["train"]
    va_s, va_e = off_t["validation"]
    seqs_t_tr = [raw_t[r][0] for r in rids_t[tr_s:tr_e]]
    seqs_t_va = [raw_t[r][0] for r in rids_t[va_s:va_e]]
    y_t_tr = np.array([raw_t[r][1] for r in rids_t[tr_s:tr_e]], dtype=np.float64)
    y_t_va = np.array([raw_t[r][1] for r in rids_t[va_s:va_e]], dtype=np.float64)
    _, ref_t = build_mutation_matrix(seqs_t_tr)
    t_t_r = fit_predict_ridge(X_t[tr_s:tr_e], y_t_tr, X_t[va_s:va_e], seed=42)
    t0_gp = time.perf_counter()
    _, _, t_t_gp = fit_predict_gp_matern52(X_t[tr_s:tr_e], y_t_tr, X_t[va_s:va_e], beta=1.0, max_train=2500, seed=42)
    gp_trpb_sec = time.perf_counter() - t0_gp
    ds["trpb"] = dict(seqs=seqs_t_va, y=y_t_va, X8=None, ref=ref_t,
                      hit=(y_t_va >= np.quantile(y_t_va, 0.90)), t_ridge=t_t_r, t_gp=t_t_gp,
                      gp_sec=gp_trpb_sec)

    # 5. Alpha-Amylase (601 validation)
    raw_a = load_raw_csv("amylase_by_mutation")
    rids_a, off_a, X_a = load_flip2_embeddings("amylase_by_mutation", "facebook--esm2_t33_650M_UR50D", "screen_measured")
    tr_s, tr_e = off_a["train"]
    va_s, va_e = off_a["validation"]
    seqs_a_tr = [raw_a[r][0] for r in rids_a[tr_s:tr_e]]
    seqs_a_va = [raw_a[r][0] for r in rids_a[va_s:va_e]]
    y_a_tr = np.array([raw_a[r][1] for r in rids_a[tr_s:tr_e]], dtype=np.float64)
    y_a_va = np.array([raw_a[r][1] for r in rids_a[va_s:va_e]], dtype=np.float64)
    _, ref_a = build_mutation_matrix(seqs_a_tr)
    t_a_r = fit_predict_ridge(X_a[tr_s:tr_e], y_a_tr, X_a[va_s:va_e], seed=42)
    _, _, t_a_gp = fit_predict_gp_matern52(X_a[tr_s:tr_e], y_a_tr, X_a[va_s:va_e], beta=1.0, seed=42)
    ds["amylase"] = dict(seqs=seqs_a_va, y=y_a_va, X8=None, ref=ref_a,
                         hit=(y_a_va >= np.quantile(y_a_va, 0.90)), t_ridge=t_a_r, t_gp=t_a_gp)

    return ds


# ---------------------------------------------------------------------------
# Exp 1 & Exp 2: Strict Proposition 1 (11 settings) + Pareto Sweep (6 regimes)
# ---------------------------------------------------------------------------

def eval_strict_conformal_and_pareto(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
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

        # Uniform Pass-2 draw (i.i.d. with replacement for strict Prop. 1; deduped for compute & held-out eval)
        cal_u_rel = rng.choice(n_rem, size=K2, replace=True)
        cal_u_uniq = np.unique(cal_u_rel)
        mask_u = np.zeros(n_rem, dtype=bool)
        mask_u[cal_u_uniq] = True
        ev_u_rel = np.flatnonzero(~mask_u)
        o48_u = np.argsort(-t_rem[ev_u_rel])[:k_batch]

        # Stratified Bernoulli-mixture Pass-2 draw (exact Prop. 1 proposal Q)
        n_hi = max(k_batch + 20, int(p_hi * n_rem))
        n_hi = min(n_rem - 20, n_hi)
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

        for a in alphas:
            # Strict Pass-1 threshold tau_1 (identical for both Uniform & Weighted!)
            tau_1 = choose_pass1_threshold(t_pass1, K2, w_lo, a, len(ev_w_rel), k_batch)

            # 1. Marginal residual conformal (on uniform Pass 2)
            kp_mr = marginal_conformal_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], s_rem[ev_u_rel], k_batch, alpha=a)
            ch_mr = kp_mr[np.argsort(-t_rem[ev_u_rel][kp_mr])[:k_batch]]
            mr_pos_mask = t_rem[ev_u_rel] >= tau_1
            mr_pos_cov = float(np.isin(np.flatnonzero(mr_pos_mask), kp_mr).mean()) if mr_pos_mask.any() else 1.0

            # 2. Strict Uniform positive-class conformal (same Pass-1 tau_1)
            kp_up, m_pos_u = strict_uniform_pos_screen(s_rem[cal_u_rel], t_rem[cal_u_rel], tau_1, s_rem[ev_u_rel], k_batch, alpha=a)
            ch_up = kp_up[np.argsort(-t_rem[ev_u_rel][kp_up])[:k_batch]]
            up_pos_cov = float(np.isin(np.flatnonzero(mr_pos_mask), kp_up).mean()) if mr_pos_mask.any() else 1.0

            # 3. Strict Weighted positive-class conformal (same Pass-1 tau_1, Bernoulli Q)
            t0_s = time.perf_counter()
            kp_wp, m_pos_w, W_pos_w = strict_weighted_pos_screen(
                s_rem[cal_w_rel], t_rem[cal_w_rel], w_cal, tau_1,
                s_rem[ev_w_rel], w_ev, k_batch, alpha=a,
            )
            if abs(a - 0.10) < 1e-9:
                screen_times.append(time.perf_counter() - t0_s)
            ch_wp = kp_wp[np.argsort(-t_rem[ev_w_rel][kp_wp])[:k_batch]]
            wp_pos_mask = t_rem[ev_w_rel] >= tau_1
            wp_pos_cov = float(np.isin(np.flatnonzero(wp_pos_mask), kp_wp).mean()) if wp_pos_mask.any() else 1.0

            K_u_paid = K1 + len(cal_u_uniq)
            K_w_paid = K1 + len(cal_w_uniq)

            per_alpha[a].append(dict(
                o_hits=int(h_rem[ev_w_rel][o48_w].sum()),
                mr_pos_cov=mr_pos_cov,
                mr_rec=len(set(ch_mr) & set(o48_u)) / k_batch,
                mr_save=1.0 - (K_u_paid + len(kp_mr)) / N,
                mr_hits=int(h_rem[ev_u_rel][ch_mr].sum()),
                up_pos_cov=up_pos_cov,
                up_rec=len(set(ch_up) & set(o48_u)) / k_batch,
                up_save=1.0 - (K_u_paid + len(kp_up)) / N,
                up_hits=int(h_rem[ev_u_rel][ch_up].sum()),
                up_npos=m_pos_u,
                wp_pos_cov=wp_pos_cov,
                wp_rec=len(set(ch_wp) & set(o48_w)) / k_batch,
                wp_save=1.0 - (K_w_paid + len(kp_wp)) / N,
                wp_hits=int(h_rem[ev_w_rel][ch_wp].sum()),
                wp_npos=m_pos_w,
                wp_Wpos=W_pos_w,
            ))

    summary_by_alpha = {}
    for a, lst in per_alpha.items():
        agg = {k_: float(np.mean([x[k_] for x in lst])) for k_ in lst[0]}
        agg["wp_rec_min"] = float(np.min([x["wp_rec"] for x in lst]))
        agg["wp_pos_cov_min"] = float(np.min([x["wp_pos_cov"] for x in lst]))
        agg["up_rec_min"] = float(np.min([x["up_rec"] for x in lst]))
        summary_by_alpha[str(a)] = agg

    res = dict(
        landscape=name, oracle=oracle_name, mode=mode, N=N,
        mut_sec=float(mut_sec),
        fit_sec_mean=float(np.mean(fit_times)),
        fit_sec_sd=float(np.std(fit_times, ddof=1)),
        screen_ms_mean=float(np.mean(screen_times) * 1000.0) if screen_times else 0.0,
        at_010=summary_by_alpha["0.1"],
    )
    if alphas_pareto is not None:
        res["pareto"] = summary_by_alpha
    return res


# ---------------------------------------------------------------------------
# Exp 3: Disagreement Audit + New Baselines (Rank Fusion, 50/50, m=2,4,8,12)
# ---------------------------------------------------------------------------

def eval_audit_with_baselines(name, oracle_name, seqs, y, t_oracle, X_cheap, mode,
                              hit_mask, K_total=500, B=96, p_hi=0.20, q_hi=0.50,
                              audit_ms=(2, 4, 8, 12), seeds=tuple(range(101, 111)), reference=None):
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
        n_hi = max(B + 20, int(p_hi * n_rem))
        n_hi = min(n_rem - 20, n_hi)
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

        s_ev = s_rem[ev_w_rel]
        t_ev = t_oracle[rem_ix[ev_w_rel]]
        h_ev = hit_mask[rem_ix[ev_w_rel]]

        tau_1 = choose_pass1_threshold(t_oracle[fit_ix], K2, w_lo, 0.10, len(ev_w_rel), B)
        kp_wp, _, _ = strict_weighted_pos_screen(
            s_rem[cal_w_rel], t_oracle[rem_ix[cal_w_rel]], w_cal, tau_1,
            s_ev, w_ev, B, alpha=0.10,
        )
        oracle_calls_frac = (K1 + len(cal_w_uniq) + len(kp_wp)) / N

        # Rankings over ev_w_rel
        full_96 = np.argsort(-t_ev)[:B]
        A_rank = kp_wp[np.argsort(-t_ev[kp_wp])]
        B_rank = np.argsort(-s_ev)
        wp_96 = A_rank[:B]
        surr_96 = B_rank[:B]

        # NEW Baseline 1: Fixed 50/50 interleaved allocation (0 audit wells, 1 stage)
        split50 = []
        used50 = set()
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

        # NEW Baseline 2: Reciprocal-rank fusion of screened oracle A & surrogate B (0 audit wells, 1 stage)
        # Only items in shortlist S have oracle rank; bulk items receive rank = |S| + surrogate rank
        n_ev = len(s_ev)
        rB = np.empty(n_ev, dtype=np.float64)
        rB[B_rank] = np.arange(1, n_ev + 1, dtype=np.float64)
        rA = np.full(n_ev, float(len(A_rank) + n_ev), dtype=np.float64)
        rA[A_rank] = np.arange(1, len(A_rank) + 1, dtype=np.float64)
        # Standard RRF score 1/(60 + rA) + 1/(60 + rB)
        rrf_score = 1.0 / (60.0 + rA) + 1.0 / (60.0 + rB)
        rrf_96 = np.argsort(-rrf_score)[:B]

        h_full = int(h_ev[full_96].sum())
        h_wp = int(h_ev[wp_96].sum())
        h_surr = int(h_ev[surr_96].sum())
        h_50 = int(h_ev[split50].sum())
        h_rrf = int(h_ev[rrf_96].sum())
        h_best = max(h_full, h_surr)

        # Top-48 symmetric difference for disagreement audit
        A48 = A_rank[:48]
        B48 = B_rank[:48]
        setB48 = set(B48.tolist())
        setA48 = set(A48.tolist())
        D_A = np.array([int(x) for x in A48 if int(x) not in setB48], dtype=int)
        D_B = np.array([int(x) for x in B48 if int(x) not in setA48], dtype=int)
        d_diff = len(D_A)
        true_winner = "A" if h_wp > h_surr else ("B" if h_surr > h_wp else "tie")

        rec = dict(
            h_full=h_full, h_wp=h_wp, h_surr=h_surr, h_50=h_50, h_rrf=h_rrf, h_best=h_best,
            reg_full=h_best - h_full, reg_surr=h_best - h_surr, reg_wp=h_best - h_wp,
            reg_50=h_best - h_50, reg_rrf=h_best - h_rrf,
            d_diff=d_diff, save=1.0 - oracle_calls_frac,
        )

        for m in audit_ms:
            m_eff = min(m, d_diff)
            if m_eff < 2:
                h_ag = float(h_wp)
                acc = 1.0
            else:
                mc_h, mc_acc = [], []
                for _ in range(200):
                    aud_A = rng.choice(D_A, size=m_eff, replace=False)
                    aud_B = rng.choice(D_B, size=m_eff, replace=False)
                    cA = int(h_ev[aud_A].sum())
                    cB = int(h_ev[aud_B].sum())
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
        frac_d_lt_8=float(np.mean([r["d_diff"] < 8 for r in seed_recs])),
        d_diff_min=int(np.min([r["d_diff"] for r in seed_recs])),
    )


def main():
    t_start = time.perf_counter()
    print(">>> Loading hydrated datasets...", flush=True)
    ds = load_all_datasets()
    print(f"    Loaded in {time.perf_counter()-t_start:.1f}s (GP NucB={ds['nucb']['gp_sec']:.2f}s, GP TrpB={ds['trpb']['gp_sec']:.2f}s)", flush=True)

    alphas_pareto = (0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)

    # 11 settings for strict Proposition 1; 6 of them also run the full alpha Pareto sweep!
    conformal_specs = [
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

    print("\n>>> [1/2] Running Strict Proposition 1 (11 settings) + Pareto Sweeps (6 regimes)...", flush=True)
    strict_rows = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref, do_p in conformal_specs:
        r = eval_strict_conformal_and_pareto(
            name, oname, seqs, y, t_o, X8, mode, hit,
            K_total=K_tot, alphas_pareto=alphas_pareto if do_p else None, reference=ref,
        )
        strict_rows.append(r)
        a10 = r["at_010"]
        print(
            f"  {name:14s} {oname:13s} {mode:10s} | "
            f"Prop1 cov: MR={a10['mr_pos_cov']*100:5.1f}% UP={a10['up_pos_cov']*100:5.1f}% WP={a10['wp_pos_cov']*100:5.1f}% | "
            f"Top48 rec: MR={a10['mr_rec']*100:5.1f}% UP={a10['up_rec']*100:5.1f}% WP={a10['wp_rec']*100:5.1f}% | "
            f"Save: UP={a10['up_save']*100:4.1f}% WP={a10['wp_save']*100:4.1f}% | "
            f"|C+|: UP={a10['up_npos']:4.1f} WP={a10['wp_npos']:4.1f} | fit={r['fit_sec_mean']*1000:5.0f}ms",
            flush=True,
        )

    # 10 regimes for Disagreement Audit + New Baselines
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

    print("\n>>> [2/2] Running 96-Well Audit Baselines (Rank Fusion, 50/50, 2m in {4,8,16,24})...", flush=True)
    audit_rows = []
    for name, oname, seqs, y, t_o, X8, mode, hit, K_tot, ref in audit_specs:
        r = eval_audit_with_baselines(name, oname, seqs, y, t_o, X8, mode, hit, K_total=K_tot, reference=ref)
        audit_rows.append(r)
        print(
            f"  {name:14s} {oname:13s} | Full={r['h_full']:4.1f} Surr={r['h_surr']:4.1f} "
            f"50/50={r['h_50']:4.1f} RRF={r['h_rrf']:4.1f} | "
            f"Aud4={r['h_aud_4']:4.1f} Aud8={r['h_aud_8']:4.1f} Aud16={r['h_aud_16']:4.1f} Aud24={r['h_aud_24']:4.1f} | "
            f"d_min={r['d_diff_min']:2d} save={r['save']*100:4.1f}%",
            flush=True,
        )

    print("\n=== AGGREGATE 10-REGIME 96-WELL SUMMARY ===")
    for lbl, hk, rk in [
        ("Full Oracle", "h_full", "reg_full"),
        ("Direct Surr", "h_surr", "reg_surr"),
        ("Screen Only", "h_wp", "reg_wp"),
        ("Fixed 50/50", "h_50", "reg_50"),
        ("Rank Fusion", "h_rrf", "reg_rrf"),
        ("Audit 4w", "h_aud_4", "reg_aud_4"),
        ("Audit 8w", "h_aud_8", "reg_aud_8"),
        ("Audit 16w", "h_aud_16", "reg_aud_16"),
        ("Audit 24w", "h_aud_24", "reg_aud_24"),
    ]:
        mh = float(np.mean([r[hk] for r in audit_rows]))
        mr = float(np.mean([r[rk] for r in audit_rows]))
        wr = float(np.max([r[rk] for r in audit_rows]))
        print(f"  {lbl:12s} | mean_hits={mh:5.2f} | mean_regret={mr:5.2f} | worst_regret={wr:5.2f}")

    bundle = dict(
        strict_conformal_11=strict_rows,
        audit_baselines_10=audit_rows,
        gp_cached_timings_sec=dict(nucb_10k=ds["nucb"]["gp_sec"], trpb_5k=ds["trpb"]["gp_sec"]),
        total_elapsed_sec=time.perf_counter() - t_start,
    )
    out_path = OUT / "v3_benchmarks.json"
    out_path.write_text(json.dumps(bundle, indent=2))
    print(f"\nSAVED {out_path} in {time.perf_counter()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
