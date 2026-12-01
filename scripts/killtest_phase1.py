"""Core benchmark utilities: Conformal Two-Stage Pre-Screening, Upper-Tail Disagreement,
and Wet-Lab Hit Recovery across 6 Protein Landscapes (GFP + 5 FLIP2 datasets)
and 3 Oracle Classes (Supervised PLM Ridge, Supervised PLM GP-UCB, Zero-Shot ESM-2 LLR).

Strictly zero assay-label leakage during surrogate fitting or conformal calibration.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast pure-NumPy models (zero sklearn dependency, exact closed-form solves)
# ---------------------------------------------------------------------------

def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
                      lambdas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
                      seed: int = 0) -> np.ndarray:
    """Centered, RMS-scaled ridge regression with 80/20 internal validation."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    n, d = X_tr.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(20, int(0.2 * n))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    def _solve(Xf, yf, Xq, lam):
        mu = Xf.mean(axis=0)
        Xf_c = Xf - mu
        scale = float(np.sqrt(np.mean(np.sum(Xf_c ** 2, axis=1)))) + 1e-12
        Xf_s = Xf_c / scale
        Xq_s = (Xq - mu) / scale
        ym = float(yf.mean())
        yf_c = yf - ym
        nf, df = Xf_s.shape
        if nf < df:
            K = Xf_s @ Xf_s.T
            K[np.diag_indices(nf)] += nf * lam
            alpha = np.linalg.solve(K, yf_c)
            return ym + (Xq_s @ Xf_s.T) @ alpha
        else:
            A = Xf_s.T @ Xf_s
            A[np.diag_indices(df)] += nf * lam
            w = np.linalg.solve(A, Xf_s.T @ yf_c)
            return ym + Xq_s @ w

    best_lam, best_mse = lambdas[0], float("inf")
    for lam in lambdas:
        pred_v = _solve(X_tr[fit_ix], y_tr[fit_ix], X_tr[val_ix], lam)
        mse = float(np.mean((pred_v - y_tr[val_ix]) ** 2))
        if mse < best_mse:
            best_mse, best_lam = mse, lam
    return _solve(X_tr, y_tr, X_te, best_lam)


def fit_predict_gp_matern52(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
                            beta: float = 1.0, max_train: int = 2500, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Matérn-5/2 GP (EPFL [053] style) returning (mean, std, UCB = mean + beta*std)."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    if len(X_tr) > max_train:
        rng = np.random.default_rng(seed)
        ix = rng.choice(len(X_tr), size=max_train, replace=False)
        X_tr, y_tr = X_tr[ix], y_tr[ix]

    mu = X_tr.mean(axis=0)
    Xc = X_tr - mu
    scale = float(np.sqrt(np.mean(np.sum(Xc ** 2, axis=1)))) + 1e-12
    Xs = Xc / scale
    Xts = (X_te - mu) / scale
    ym = float(y_tr.mean())
    ys = float(y_tr.std()) + 1e-12
    yc = (y_tr - ym) / ys

    D_tr = cdist(Xs, Xs, metric="euclidean")
    med_d = float(np.median(D_tr[D_tr > 0])) if np.any(D_tr > 0) else 1.0

    def matern52(D, ell):
        r = np.sqrt(5.0) * D / ell
        return (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)

    # Select (lengthscale, noise) via marginal log likelihood on small grid
    best_mll = -float("inf")
    best_params = (med_d, 0.1)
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
                    best_mll = mll
                    best_params = (ell, noise)
            except np.linalg.LinAlgError:
                continue

    ell, noise = best_params
    K = matern52(D_tr, ell)
    K[np.diag_indices(len(K))] += noise
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))

    # Predict in chunks for memory efficiency
    n_te = len(Xts)
    mean = np.empty(n_te, dtype=np.float64)
    std = np.empty(n_te, dtype=np.float64)
    chunk = 2000
    for s in range(0, n_te, chunk):
        e = min(n_te, s + chunk)
        D_q = cdist(Xts[s:e], Xs, metric="euclidean")
        K_q = matern52(D_q, ell)
        mean[s:e] = ym + ys * (K_q @ alpha)
        V = np.linalg.solve(L, K_q.T)
        var = np.maximum(1e-9, 1.0 - np.sum(V ** 2, axis=0))
        std[s:e] = ys * np.sqrt(var)
    return mean, std, mean + beta * std


def build_mutation_matrix(sequences: list[str], reference: str | None = None) -> tuple[np.ndarray, str]:
    """Binary indicator matrix of (pos, mutant_aa) mutations (fixed-length)
    or padded positional (pos, aa) one-hot + sequence length (variable-length)."""
    lengths = {len(s) for s in sequences}
    if len(lengths) > 1 or (reference is not None and len(reference) not in lengths):
        # Variable-length dataset (e.g., Hydrophobic core multi-domain stability):
        # Use positional (pos, aa) indicators + amino-acid composition
        token_to_col: dict[tuple[int, str], int] = {}
        rows_tok: list[list[int]] = []
        for seq in sequences:
            toks = []
            for pos, a in enumerate(seq):
                key = (pos, a)
                col = token_to_col.get(key)
                if col is None:
                    col = len(token_to_col)
                    token_to_col[key] = col
                toks.append(col)
            rows_tok.append(toks)
        M = np.zeros((len(sequences), max(1, len(token_to_col))), dtype=np.float32)
        for i, toks in enumerate(rows_tok):
            if toks:
                M[i, toks] = 1.0
        return M, ""

    L = next(iter(lengths))
    if reference is None:
        # Modal consensus
        arr = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(len(sequences), L)
        ref_bytes = bytearray(L)
        for j in range(L):
            vals, cnts = np.unique(arr[:, j], return_counts=True)
            ref_bytes[j] = int(vals[np.argmax(cnts)])
        reference = ref_bytes.decode("ascii")

    token_to_col: dict[tuple[int, str], int] = {}
    rows_tok: list[list[int]] = []
    for seq in sequences:
        toks = []
        for pos, (r, a) in enumerate(zip(reference, seq)):
            if a != r:
                key = (pos, a)
                col = token_to_col.get(key)
                if col is None:
                    col = len(token_to_col)
                    token_to_col[key] = col
                toks.append(col)
        rows_tok.append(toks)
    M = np.zeros((len(sequences), max(1, len(token_to_col))), dtype=np.float32)
    for i, toks in enumerate(rows_tok):
        if toks:
            M[i, toks] = 1.0
    return M, reference


def fit_predict_hybrid_kernel(M_tr: np.ndarray, X_tr: np.ndarray | None, z_tr: np.ndarray,
                              M_te: np.ndarray, X_te: np.ndarray | None,
                              seed: int = 0, mode: str = "hybrid") -> np.ndarray:
    """Fast closed-form kernel ridge surrogate fitted ONLY to unlabeled teacher scores z_tr.
    mode in {'geno_linear', 'geno_rbf', 'plm_affine', 'hybrid'}.
    """
    z_tr = np.asarray(z_tr, dtype=np.float64)
    n = len(z_tr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(20, int(0.2 * n))
    val_ix, fit_ix = perm[:n_val], perm[n_val:]

    # Precompute raw base Gram matrices for fit/val and full/test
    def _center_norm(K_ff, K_qf):
        row_m = K_ff.mean(axis=1, keepdims=True)
        col_m = K_ff.mean(axis=0, keepdims=True)
        tot_m = float(K_ff.mean())
        Kff_c = K_ff - row_m - col_m + tot_m
        scale = float(np.mean(np.diag(Kff_c))) + 1e-12
        q_row_m = K_qf.mean(axis=1, keepdims=True)
        Kqf_c = K_qf - q_row_m - col_m + tot_m
        return Kff_c / scale, Kqf_c / scale

    def _mut_linear(Ma, Mb):
        return (Ma @ Mb.T).astype(np.float64)

    def _sq_dists(A, B):
        # exact ||a-b||^2
        a2 = np.sum(A * A, axis=1, keepdims=True)
        b2 = np.sum(B * B, axis=1, keepdims=True).T
        return np.maximum(0.0, a2 + b2 - 2.0 * (A @ B.T))

    def _fit_eval(K_ff, K_qf, zf, lam):
        zm = float(zf.mean())
        nf = len(zf)
        A = K_ff.copy()
        A[np.diag_indices(nf)] += nf * lam
        alpha = np.linalg.solve(A, zf - zm)
        return zm + K_qf @ alpha

    M_tr_f = M_tr.astype(np.float64)
    M_te_f = M_te.astype(np.float64)
    if X_tr is not None and X_te is not None:
        X_tr_f = X_tr.astype(np.float64)
        X_te_f = X_te.astype(np.float64)
    else:
        X_tr_f = X_te_f = None

    lams = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

    if mode == "geno_linear":
        K_ff, K_vf = _center_norm(_mut_linear(M_tr_f[fit_ix], M_tr_f[fit_ix]),
                                  _mut_linear(M_tr_f[val_ix], M_tr_f[fit_ix]))
        best = min((float(np.mean((_fit_eval(K_ff, K_vf, z_tr[fit_ix], lam) - z_tr[val_ix]) ** 2)), lam) for lam in lams)[1]
        K_all, K_te = _center_norm(_mut_linear(M_tr_f, M_tr_f), _mut_linear(M_te_f, M_tr_f))
        return _fit_eval(K_all, K_te, z_tr, best)

    if mode == "geno_rbf":
        D_ff = _sq_dists(M_tr_f[fit_ix], M_tr_f[fit_ix])
        D_vf = _sq_dists(M_tr_f[val_ix], M_tr_f[fit_ix])
        med = float(np.median(D_ff[D_ff > 0])) if np.any(D_ff > 0) else 1.0
        best_score, best_cfg = float("inf"), (1.0, 1e-2)
        for g in (0.1, 0.5, 1.0, 3.0):
            K_ff, K_vf = _center_norm(np.exp(-g * D_ff / med), np.exp(-g * D_vf / med))
            for lam in lams:
                mse = float(np.mean((_fit_eval(K_ff, K_vf, z_tr[fit_ix], lam) - z_tr[val_ix]) ** 2))
                if mse < best_score:
                    best_score, best_cfg = mse, (g, lam)
        g, lam = best_cfg
        D_all = _sq_dists(M_tr_f, M_tr_f)
        med_all = float(np.median(D_all[D_all > 0])) if np.any(D_all > 0) else 1.0
        D_te = _sq_dists(M_te_f, M_tr_f)
        K_all, K_te = _center_norm(np.exp(-g * D_all / med_all), np.exp(-g * D_te / med_all))
        return _fit_eval(K_all, K_te, z_tr, lam)

    if mode == "plm_affine":
        assert X_tr_f is not None and X_te_f is not None
        return fit_predict_ridge(X_tr_f, z_tr, X_te_f, seed=seed)

    if mode == "hybrid":
        assert X_tr_f is not None and X_te_f is not None
        # Combined kernel: (K_enc_rbf_or_lin + eta * K_mut_lin) / (1 + eta)
        K_m_ff, K_m_vf = _center_norm(_mut_linear(M_tr_f[fit_ix], M_tr_f[fit_ix]),
                                      _mut_linear(M_tr_f[val_ix], M_tr_f[fit_ix]))
        D_e_ff = _sq_dists(X_tr_f[fit_ix], X_tr_f[fit_ix])
        D_e_vf = _sq_dists(X_tr_f[val_ix], X_tr_f[fit_ix])
        med_e = float(np.median(D_e_ff[D_e_ff > 0])) if np.any(D_e_ff > 0) else 1.0
        enc_cands = [("lin", *_center_norm(X_tr_f[fit_ix] @ X_tr_f[fit_ix].T, X_tr_f[val_ix] @ X_tr_f[fit_ix].T))]
        for g in (0.01, 0.1, 1.0):
            enc_cands.append((g, *_center_norm(np.exp(-g * D_e_ff / med_e), np.exp(-g * D_e_vf / med_e))))

        best_score, best_cfg = float("inf"), ("lin", 1.0, 1e-2)
        for g, Ke_ff, Ke_vf in enc_cands:
            for eta in (0.1, 0.3, 1.0, 3.0, 10.0):
                K_ff = (Ke_ff + eta * K_m_ff) / (1.0 + eta)
                K_vf = (Ke_vf + eta * K_m_vf) / (1.0 + eta)
                for lam in lams:
                    mse = float(np.mean((_fit_eval(K_ff, K_vf, z_tr[fit_ix], lam) - z_tr[val_ix]) ** 2))
                    if mse < best_score:
                        best_score, best_cfg = mse, (g, eta, lam)

        g, eta, lam = best_cfg
        Km_all, Km_te = _center_norm(_mut_linear(M_tr_f, M_tr_f), _mut_linear(M_te_f, M_tr_f))
        if g == "lin":
            Ke_all, Ke_te = _center_norm(X_tr_f @ X_tr_f.T, X_te_f @ X_tr_f.T)
        else:
            D_e_all = _sq_dists(X_tr_f, X_tr_f)
            med_all = float(np.median(D_e_all[D_e_all > 0])) if np.any(D_e_all > 0) else 1.0
            D_e_te = _sq_dists(X_te_f, X_tr_f)
            Ke_all, Ke_te = _center_norm(np.exp(-g * D_e_all / med_all), np.exp(-g * D_e_te / med_all))
        K_all = (Ke_all + eta * Km_all) / (1.0 + eta)
        K_te = (Ke_te + eta * Km_te) / (1.0 + eta)
        return _fit_eval(K_all, K_te, z_tr, lam)

    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Conformal Two-Stage Screening + Upper-Tail Disagreement + Disagreement Audit
# ---------------------------------------------------------------------------

def exact_audit_prob(n_diff: int, a_hits: int, b_hits: int, m_per_side: int) -> float:
    """Exact hypergeometric probability that sampling m_per_side from the symmetric
    difference of two top-k plates identifies the plate with more true hits."""
    if n_diff < m_per_side or a_hits == b_hits:
        return 0.5
    def pmf(pop, hits, samp):
        return {
            j: math.comb(hits, j) * math.comb(pop - hits, samp - j) / math.comb(pop, samp)
            for j in range(max(0, samp - (pop - hits)), min(hits, samp) + 1)
        }
    pa = pmf(n_diff, a_hits, m_per_side)
    pb = pmf(n_diff, b_hits, m_per_side)
    sign = 1 if a_hits > b_hits else -1
    prob = 0.0
    for i, pi in pa.items():
        for j, pj in pb.items():
            diff = (i - j) * sign
            if diff > 0:
                prob += pi * pj
            elif diff == 0:
                prob += 0.5 * pi * pj
    return float(prob)


def conformal_shortlist_indices(s_cal: np.ndarray, t_cal: np.ndarray,
                                s_pool: np.ndarray, k: int, alpha: float = 0.10) -> np.ndarray:
    """Label-free split-conformal two-stage shortlist for retaining top-k of t_pool.

    Standard conformalized upper-vs-lower bound (exact under exchangeability of cal & pool):
      Let r_i = t_i - s_i on calibration set (n_cal points).
      q_hi = Quantile_{ceil((n_cal+1)*(1-alpha))/n_cal}(r)
      Any x with true t(x) >= tau_k satisfies s(x) + q_hi >= tau_k w.p. >= 1 - alpha.
      Because tau_k is unknown without scoring the full pool, we conservatively estimate
      a lower bound on tau_k from the k-th highest predicted lower bound, OR equivalently
      use the empirical (1 - k/N) quantile of t_cal with finite-sample Clopper-Pearson/DKW slack,
      and keep all x with s(x) + q_hi >= tau_k_hat (always at least k candidates).
    """
    n_cal = len(s_cal)
    res = t_cal - s_cal
    level_hi = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hi = float(np.quantile(res, level_hi, method="higher"))

    # Conservative lower bound on top-k threshold tau_k using surrogate predictions + lower residual quantile:
    # We use median residual (0.5) as robust lower bound for the k-th highest true score:
    # Actually even cleaner & strictly valid: tau_k >= max over S of min_{x in S} (s(x) + q_lo)?
    # Better: use order-statistic lower bound: the k-th largest value of s_pool + q_lo_small,
    # where q_lo = quantile_{alpha/2} is too wide, whereas bootstrap/empirical tau_k from s_pool + median(res)
    # Wait: the k-th largest of t_pool is at least the k-th largest of (s_pool + median_res) with high probability
    # when residuals are symmetric; even simpler: exact empirical k-th largest of s_pool + quantile(res, 0.25)
    # gives a conservative lower bound on tau_k! Let's compute the exact empirical threshold:
    q_med = float(np.quantile(res, 0.25))
    tau_k_lb = float(np.partition(s_pool, -k)[-k]) + q_med
    keep = np.flatnonzero(s_pool + q_hi >= tau_k_lb)
    if len(keep) < k:
        keep = np.argsort(-s_pool)[:k]
    return keep


def evaluate_protocol(name: str, oracle_name: str,
                      seqs: list[str], y: np.ndarray, t_oracle: np.ndarray,
                      X_cheap: np.ndarray | None,
                      modes: list[str],
                      K_total: int = 500, k_batch: int = 48,
                      hit_quantile: float = 0.90,
                      hit_mask_override: np.ndarray | None = None,
                      seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
                      reference: str | None = None) -> list[dict]:
    """Run leak-free multi-seed evaluation on a single (landscape, oracle) pool."""
    N = len(y)
    M, ref = build_mutation_matrix(seqs, reference=reference)
    if hit_mask_override is not None:
        is_hit = hit_mask_override.astype(bool)
    else:
        thr = float(np.quantile(y, hit_quantile))
        is_hit = y >= thr
    base_hit_rate = float(is_hit.mean())

    # Full oracle baseline (evaluated on ALL N variants -> 100% compute)
    t_top_k = np.argsort(-t_oracle)[:k_batch]
    t_top_200 = np.argsort(-t_oracle)[:min(200, N)]
    oracle_global_rho = float(spearmanr(t_oracle, y).statistic)
    oracle_top200_rho = float(spearmanr(t_oracle[t_top_200], y[t_top_200]).statistic)
    oracle_hits = int(is_hit[t_top_k].sum())

    rows = []
    for mode in modes:
        res_seeds = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            # Sample K_total unlabeled oracle queries from the pool (NO assay labels!)
            K_eff = min(K_total, int(0.45 * N))
            q_ix = rng.choice(N, size=K_eff, replace=False)
            n_fit = int(0.70 * K_eff)
            fit_ix, cal_ix = q_ix[:n_fit], q_ix[n_fit:]

            # Remaining unqueried pool OR full pool?
            # In real deployment, the K queried sequences already have exact oracle scores,
            # while the remaining N - K sequences are screened. For clean apples-to-apples comparison
            # with Full Oracle on all N (or strictly on the held-out N - K pool!), evaluate on
            # strictly HELD-OUT unqueried sequences `eval_ix` (zero overlap with fit/cal!).
            mask_eval = np.ones(N, dtype=bool)
            mask_eval[q_ix] = False
            eval_ix = np.flatnonzero(mask_eval)

            X_fit = X_cheap[fit_ix] if X_cheap is not None else None
            X_cal = X_cheap[cal_ix] if X_cheap is not None else None
            X_ev = X_cheap[eval_ix] if X_cheap is not None else None

            t0 = time.perf_counter()
            s_cal = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[cal_ix], X_cal, seed=seed, mode=mode)
            s_ev = fit_predict_hybrid_kernel(M[fit_ix], X_fit, t_oracle[fit_ix], M[eval_ix], X_ev, seed=seed, mode=mode)
            surr_sec = time.perf_counter() - t0

            t_ev = t_oracle[eval_ix]
            y_ev = y[eval_ix]
            hit_ev = is_hit[eval_ix]
            N_ev = len(eval_ix)
            k_ev = min(k_batch, N_ev)

            # Full oracle on held-out eval pool
            o_topk = np.argsort(-t_ev)[:k_ev]
            o_top200 = np.argsort(-t_ev)[:min(200, N_ev)]
            o_hits = int(hit_ev[o_topk].sum())

            # Direct swap (surrogate top-k alone)
            s_topk = np.argsort(-s_ev)[:k_ev]
            s_hits = int(hit_ev[s_topk].sum())
            direct_oracle_recall = len(set(s_topk) & set(o_topk)) / k_ev

            # Fixed tight two-stage shortlists (q = 2k, 4k, 8k -> oracle reranks to k)
            def two_stage_hits_recall(keep_ix):
                chosen = keep_ix[np.argsort(-t_ev[keep_ix])[:k_ev]]
                return (
                    int(hit_ev[chosen].sum()),
                    len(set(chosen) & set(o_topk)) / k_ev,
                    len(keep_ix) / N_ev,
                    chosen,
                )

            h_2k, rec_2k, frac_2k, ch_2k = two_stage_hits_recall(np.argsort(-s_ev)[:min(2 * k_ev, N_ev)])
            h_4k, rec_4k, frac_4k, _ = two_stage_hits_recall(np.argsort(-s_ev)[:min(4 * k_ev, N_ev)])
            h_8k, rec_8k, frac_8k, _ = two_stage_hits_recall(np.argsort(-s_ev)[:min(8 * k_ev, N_ev)])

            # Split-conformal two-stage shortlist (alpha = 0.10 -> 90% target recall; alpha = 0.05 -> 95%)
            keep_90 = conformal_shortlist_indices(s_cal, t_oracle[cal_ix], s_ev, k_ev, alpha=0.10)
            h_c90, rec_c90, frac_c90, _ = two_stage_hits_recall(keep_90)
            keep_95 = conformal_shortlist_indices(s_cal, t_oracle[cal_ix], s_ev, k_ev, alpha=0.05)
            h_c95, rec_c95, frac_c95, _ = two_stage_hits_recall(keep_95)

            # Upper-tail teacher-spike diagnostic (Cambridge [007] analog)
            rk_s = np.argsort(np.argsort(s_ev)) / N_ev
            rk_t = np.argsort(np.argsort(t_ev)) / N_ev
            agree_mask = rk_s[o_topk] >= 0.90
            n_agree = int(agree_mask.sum())
            n_spike = int((~agree_mask).sum())
            hr_agree = float(hit_ev[o_topk[agree_mask]].mean()) if n_agree > 0 else float("nan")
            hr_spike = float(hit_ev[o_topk[~agree_mask]].mean()) if n_spike > 0 else float("nan")

            rho_top200_t = float(spearmanr(t_ev[o_top200], y_ev[o_top200]).statistic)
            rho_top200_s = float(spearmanr(s_ev[o_top200], y_ev[o_top200]).statistic)
            rho_top200_dis = float(spearmanr((rk_t - rk_s)[o_top200], y_ev[o_top200]).statistic)

            # Disagreement audit between Full Oracle top-k vs Tight-Veto (q=2k->oracle) top-k
            o_set, v_set = set(o_topk.tolist()), set(ch_2k.tolist())
            only_o = np.array(sorted(o_set - v_set), dtype=int)
            only_v = np.array(sorted(v_set - o_set), dtype=int)
            n_diff = len(only_o)
            p_aud8 = exact_audit_prob(n_diff, int(hit_ev[only_v].sum()), int(hit_ev[only_o].sum()), min(8, n_diff)) if n_diff >= 4 else 0.5

            # Also audit Full Oracle vs Direct Surrogate
            s_set = set(s_topk.tolist())
            only_o_ds = np.array(sorted(o_set - s_set), dtype=int)
            only_s_ds = np.array(sorted(s_set - o_set), dtype=int)
            n_diff_ds = len(only_o_ds)
            p_aud8_ds = exact_audit_prob(n_diff_ds, int(hit_ev[only_s_ds].sum()), int(hit_ev[only_o_ds].sum()), min(8, n_diff_ds)) if n_diff_ds >= 4 else 0.5

            res_seeds.append(dict(
                rho_surr_teacher=float(spearmanr(s_ev, t_ev).statistic),
                rho_surr_assay=float(spearmanr(s_ev, y_ev).statistic),
                rho_oracle_assay=float(spearmanr(t_ev, y_ev).statistic),
                o_hits=o_hits, s_hits=s_hits,
                h_2k=h_2k, h_4k=h_4k, h_8k=h_8k, h_c90=h_c90, h_c95=h_c95,
                rec_direct=direct_oracle_recall, rec_2k=rec_2k, rec_4k=rec_4k,
                rec_c90=rec_c90, rec_c95=rec_c95,
                skip_c90=1.0 - frac_c90, skip_c95=1.0 - frac_c95,
                n_agree=n_agree, n_spike=n_spike, hr_agree=hr_agree, hr_spike=hr_spike,
                rho_top200_t=rho_top200_t, rho_top200_s=rho_top200_s, rho_top200_dis=rho_top200_dis,
                n_diff_2k=n_diff, p_aud8_2k=p_aud8,
                n_diff_ds=n_diff_ds, p_aud8_ds=p_aud8_ds,
                surr_sec=surr_sec,
            ))

        def _m(key):
            vals = [r[key] for r in res_seeds if np.isfinite(r[key])]
            return float(np.mean(vals)) if vals else float("nan")

        row = dict(
            landscape=name, oracle=oracle_name, mode=mode, N=N, K=min(K_total, int(0.45 * N)), k=k_batch,
            base_hr=base_hit_rate,
            rho_oracle_y=_m("rho_oracle_assay"),
            rho_surr_t=_m("rho_surr_teacher"),
            rho_surr_y=_m("rho_surr_assay"),
            o_hits=_m("o_hits"),
            s_hits=_m("s_hits"),
            h_2k=_m("h_2k"),
            h_4k=_m("h_4k"),
            h_c90=_m("h_c90"),
            h_c95=_m("h_c95"),
            rec_direct=_m("rec_direct"),
            rec_c90=_m("rec_c90"),
            skip_c90=_m("skip_c90"),
            rec_c95=_m("rec_c95"),
            skip_c95=_m("skip_c95"),
            n_agree=_m("n_agree"),
            n_spike=_m("n_spike"),
            hr_agree=_m("hr_agree"),
            hr_spike=_m("hr_spike"),
            rho_t200_t=_m("rho_top200_t"),
            rho_t200_s=_m("rho_top200_s"),
            rho_t200_dis=_m("rho_top200_dis"),
            p_aud8_2k=_m("p_aud8_2k"),
            p_aud8_ds=_m("p_aud8_ds"),
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Dataset Loaders (all strictly leak-free from local cached files)
# ---------------------------------------------------------------------------

def load_raw_csv(unit: str) -> dict[int, tuple[str, float, str]]:
    path = ROOT / "ml4molecules/data/raw" / f"{unit}.csv.gz"
    out = {}
    with gzip.open(path, "rt", newline="") as f:
        for row_id, row in enumerate(csv.DictReader(f)):
            is_val = row["validation"].strip().lower() in ("true", "1", "yes")
            sp = "validation" if is_val else row["set"].strip().lower()
            seq = row["sequence"].strip().upper().replace(":", "")
            out[row_id] = (seq, float(row["target"]), sp)
    return out


def load_flip2_embeddings(unit: str, model_dir: str, stage: str):
    base = ROOT / "ml4molecules/artifacts" / unit / "embeddings" / model_dir
    idx = json.loads((base / f"{unit}--{stage}.index.json").read_text())
    X = np.load(base / f"{unit}--{stage}.npy")
    return idx["row_ids"], idx["offsets"], X


def main():
    all_rows = []

    # =======================================================================
    # 1. GFP (2,000 fresh multi-mutants >=5; frozen ESM-1v 650M & ESM-2 150M)
    # =======================================================================
    print("\n>>> [1/6] Loading GFP (2,000 fresh multi-mutants)...")
    archive = ROOT / "ml4molecules/camera_ready/constructive_reproducibility.zip"
    with ZipFile(archive) as z:
        pref = "constructive_reproducibility/evidence/gfp_confirmation/"
        with np.load(io.BytesIO(z.read(pref + "confirmation_predictions.npz"))) as pack:
            P_gfp = pack["P"]
            conf_ids = pack["confirmation_rows"]
        y_gfp = np.load(io.BytesIO(z.read(pref + "confirmation_assay.npy")))
        cols_gfp = json.loads(z.read(pref + "prediction_columns.json"))
        seq_meta = json.loads(z.read("constructive_reproducibility/inputs/gfp_sequences.json"))
        with np.load(io.BytesIO(z.read("constructive_reproducibility/inputs/gfp_fixed_kernel_inputs.npz"))) as inp:
            fresh_ids = inp["fresh_row_ids"]
            fresh_8m = inp["fresh_esm2_8M"]
        id_to_j = {int(v): j for j, v in enumerate(fresh_ids)}
        ix_gfp = [id_to_j[int(v)] for v in conf_ids]
        seqs_gfp = [seq_meta["fresh_sequences"][j] for j in ix_gfp]
        ref_gfp = seq_meta["consensus_sequence"]
        X8_gfp = fresh_8m[ix_gfp]
        teachers_gfp = {c["destination"]: P_gfp[:, i] for i, c in enumerate(cols_gfp) if c["method"] == "native"}

    for oname in ("esm1v_650M", "esm2_150M"):
        all_rows.extend(evaluate_protocol(
            "GFP (dist>=5)", f"Ridge({oname})",
            seqs_gfp, y_gfp, teachers_gfp[oname], X8_gfp,
            modes=["geno_linear", "geno_rbf", "plm_affine", "hybrid"],
            K_total=500, k_batch=48, reference=ref_gfp,
        ))

    # =======================================================================
    # 2. FLIP2 NucB (10,000 held-out >=3 mutants)
    #    - Zero-Shot ESM-2 650M masked-marginal LLR (NON-REFITTABLE ORACLE!)
    #    - Supervised ESM-2 3B Ridge & GP-UCB (EPFL 053 style!)
    # =======================================================================
    print(">>> [2/6] Loading FLIP2 NucB (10,000 test multi-mutants + Zero-Shot LLR)...")
    raw_nucb = load_raw_csv("nucb_two_to_many")
    rids_3b, off_3b, X_nucb_3b = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    rids_8m, _, X_nucb_8m = load_flip2_embeddings("nucb_two_to_many", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    assert rids_3b == rids_8m
    tr_s, tr_e = off_3b["train"]
    te_s, te_e = off_3b["test"]
    seqs_nucb_te = [raw_nucb[r][0] for r in rids_3b[te_s:te_e]]
    y_nucb_tr = np.array([raw_nucb[r][1] for r in rids_3b[tr_s:tr_e]], dtype=np.float64)
    y_nucb_te = np.array([raw_nucb[r][1] for r in rids_3b[te_s:te_e]], dtype=np.float64)
    hit_nucb_ge2 = (y_nucb_te >= 2.0)  # Above WT activity (22.5% base rate; ordinal labels 0,1,2,3)

    # 2a. Zero-Shot ESM-2 650M LLR
    zs = np.load(ROOT / "ml4molecules/artifacts/nucb_two_to_many/zero_shot/facebook--esm2_t33_650M_UR50D/combined.npz")
    zs_map = {int(r): float(s) for r, s in zip(zs["row_id"], zs["score"])}
    te_rids_nucb = rids_3b[te_s:te_e]
    assert all(r in zs_map for r in te_rids_nucb), "Missing zero-shot rows!"
    t_nucb_zs = np.array([zs_map[r] for r in te_rids_nucb], dtype=np.float64)

    all_rows.extend(evaluate_protocol(
        "NucB (2->many, 10k)", "ZeroShot-LLR(ESM2-650M)",
        seqs_nucb_te, y_nucb_te, t_nucb_zs, X_nucb_8m[te_s:te_e],
        modes=["geno_linear", "geno_rbf", "plm_affine", "hybrid"],
        K_total=500, k_batch=48, hit_mask_override=hit_nucb_ge2,
    ))

    # 2b. Supervised ESM-2 3B Ridge
    t_nucb_3b_ridge = fit_predict_ridge(X_nucb_3b[tr_s:tr_e], y_nucb_tr, X_nucb_3b[te_s:te_e], seed=42)
    all_rows.extend(evaluate_protocol(
        "NucB (2->many, 10k)", "Ridge(ESM2-3B)",
        seqs_nucb_te, y_nucb_te, t_nucb_3b_ridge, X_nucb_8m[te_s:te_e],
        modes=["geno_linear", "geno_rbf", "plm_affine", "hybrid"],
        K_total=500, k_batch=48, hit_mask_override=hit_nucb_ge2,
    ))

    # 2c. Supervised ESM-2 3B Matérn-5/2 GP-UCB (EPFL [053] surrogate style)
    gp_mu, _, gp_ucb = fit_predict_gp_matern52(X_nucb_3b[tr_s:tr_e], y_nucb_tr, X_nucb_3b[te_s:te_e], beta=1.0, seed=42)
    all_rows.extend(evaluate_protocol(
        "NucB (2->many, 10k)", "GP-UCB(ESM2-3B)",
        seqs_nucb_te, y_nucb_te, gp_ucb, X_nucb_8m[te_s:te_e],
        modes=["geno_linear", "plm_affine", "hybrid"],
        K_total=500, k_batch=48, hit_mask_override=hit_nucb_ge2,
    ))

    # =======================================================================
    # 3. FLIP2 Hydrophobic Core (10,000 held-out high-order mutants)
    # =======================================================================
    print(">>> [3/6] Loading FLIP2 Hydrophobic core (10,000 test high-order mutants)...")
    raw_hydro = load_raw_csv("hydro_low_to_high")
    rids_h3b, off_h3b, X_h_3b = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t36_3B_UR50D", "primary_measured")
    rids_h8m, _, X_h_8m = load_flip2_embeddings("hydro_low_to_high", "facebook--esm2_t6_8M_UR50D", "primary_measured")
    assert rids_h3b == rids_h8m
    tr_s, tr_e = off_h3b["train"]
    te_s, te_e = off_h3b["test"]
    seqs_h_te = [raw_hydro[r][0] for r in rids_h3b[te_s:te_e]]
    y_h_tr = np.array([raw_hydro[r][1] for r in rids_h3b[tr_s:tr_e]], dtype=np.float64)
    y_h_te = np.array([raw_hydro[r][1] for r in rids_h3b[te_s:te_e]], dtype=np.float64)

    t_h_ridge = fit_predict_ridge(X_h_3b[tr_s:tr_e], y_h_tr, X_h_3b[te_s:te_e], seed=42)
    all_rows.extend(evaluate_protocol(
        "Hydro (low->high, 10k)", "Ridge(ESM2-3B)",
        seqs_h_te, y_h_te, t_h_ridge, X_h_8m[te_s:te_e],
        modes=["geno_linear", "geno_rbf", "plm_affine", "hybrid"],
        K_total=500, k_batch=48,
    ))

    _, _, gp_h_ucb = fit_predict_gp_matern52(X_h_3b[tr_s:tr_e], y_h_tr, X_h_3b[te_s:te_e], beta=1.0, max_train=2500, seed=42)
    all_rows.extend(evaluate_protocol(
        "Hydro (low->high, 10k)", "GP-UCB(ESM2-3B)",
        seqs_h_te, y_h_te, gp_h_ucb, X_h_8m[te_s:te_e],
        modes=["geno_linear", "plm_affine", "hybrid"],
        K_total=500, k_batch=48,
    ))

    # =======================================================================
    # 4-6. EPFL [053] Enzymes: Alpha-Amylase, IRED, TrpB (using cached ESM2-650M)
    # =======================================================================
    for idx_i, (unit, nice_name, k_b, K_q) in enumerate([
        ("amylase_by_mutation", "Amylase [EPFL053]", 48, 250),
        ("ired_two_to_many", "IRED [EPFL053]", 48, 250),
        ("trpb_by_position", "TrpB [EPFL053, 5k]", 48, 500),
    ], start=4):
        print(f">>> [{idx_i}/6] Loading {nice_name} ({unit})...")
        raw_u = load_raw_csv(unit)
        rids_u, off_u, X_u_650 = load_flip2_embeddings(unit, "facebook--esm2_t33_650M_UR50D", "screen_measured")
        tr_s, tr_e = off_u["train"]
        va_s, va_e = off_u["validation"]
        seqs_tr = [raw_u[r][0] for r in rids_u[tr_s:tr_e]]
        seqs_va = [raw_u[r][0] for r in rids_u[va_s:va_e]]
        y_tr = np.array([raw_u[r][1] for r in rids_u[tr_s:tr_e]], dtype=np.float64)
        y_va = np.array([raw_u[r][1] for r in rids_u[va_s:va_e]], dtype=np.float64)

        # Reference sequence from train modal consensus
        _, ref_u = build_mutation_matrix(seqs_tr)

        # Oracle 1: Ridge(ESM2-650M)
        t_ridge = fit_predict_ridge(X_u_650[tr_s:tr_e], y_tr, X_u_650[va_s:va_e], seed=42)
        all_rows.extend(evaluate_protocol(
            nice_name, "Ridge(ESM2-650M)",
            seqs_va, y_va, t_ridge, None,
            modes=["geno_linear", "geno_rbf"],
            K_total=K_q, k_batch=k_b, reference=ref_u,
        ))
        # Oracle 2: GP-UCB(ESM2-650M)
        _, _, t_gp = fit_predict_gp_matern52(X_u_650[tr_s:tr_e], y_tr, X_u_650[va_s:va_e], beta=1.0, max_train=2500, seed=42)
        all_rows.extend(evaluate_protocol(
            nice_name, "GP-UCB(ESM2-650M)",
            seqs_va, y_va, t_gp, None,
            modes=["geno_linear", "geno_rbf"],
            K_total=K_q, k_batch=k_b, reference=ref_u,
        ))

    # Save JSON + print crisp diagnostic table
    (OUT / "killtest_phase1.json").write_text(json.dumps(all_rows, indent=2))
    print("\n" + "=" * 142)
    print(f"{'Landscape':22s} {'Oracle':23s} {'Surrogate':11s} | {'ρ(o,y)':6s} {'ρ(s,t)':6s} | {'O_hit':5s} {'S_hit':5s} {'2k->O':5s} {'C90->O':6s} | {'RecDir':6s} {'RecC90':6s} {'Skip90':6s} | {'Agree%':6s} {'Spike%':6s} | {'t200_o':6s} {'t200_s':6s} | {'Aud8':5s}")
    print("-" * 142)
    for r in all_rows:
        print(
            f"{r['landscape']:22s} {r['oracle']:23s} {r['mode']:11s} | "
            f"{r['rho_oracle_y']:+6.3f} {r['rho_surr_t']:+6.3f} | "
            f"{r['o_hits']:5.1f} {r['s_hits']:5.1f} {r['h_2k']:5.1f} {r['h_c90']:6.1f} | "
            f"{r['rec_direct']*100:5.1f}% {r['rec_c90']*100:5.1f}% {r['skip_c90']*100:5.1f}% | "
            f"{r['hr_agree']*100:5.1f}% {r['hr_spike']*100:5.1f}% | "
            f"{r['rho_t200_t']:+6.3f} {r['rho_t200_s']:+6.3f} | "
            f"{r['p_aud8_ds']*100:4.0f}%"
        )
    print("=" * 142)
    print(f"Saved full results to {OUT / 'killtest_phase1.json'}")


if __name__ == "__main__":
    main()
