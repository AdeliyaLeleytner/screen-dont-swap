"""Generate all five publication-grade figures for v4.0 (RSC Digital Discovery & bioRxiv v2).

Upgrades from v3.5 -> v4.0:
  - Fig 1: Protocol + 10-regime 96-well results (exact without-replacement Prop. 1)
  - Fig 2: Adds Fixed-Percentile (FP40) baseline in Panel (b) proving blind shortlisting fails
           on weak surrogates (67.4% Amylase, 79.4% NucB GP-UCB) while conformal adapts;
           honest calibrated-coverage framing in Panels (c)-(d)
  - Fig 3: Upgraded 2x2 mechanistic figure adding Panel (c) Causal Regularization Sweep
           (lambda 1e-6 -> 1e2: trap mutations plunge 33.0 -> 3.3 as hits surge 14.5 -> 54.7)
           and Panel (d) Cross-Landscape Library-Prior Failure (NucB 71 vs Hydro 0, TrpB 2,
           Amylase 6, GFP 12) alongside GFP replication in text!
  - Fig 4: Panel (a) now includes ALL honest 16-well adaptive baselines (Sup-seq refit 16w,
           Sup-rank refit 16w, Random pilot 16w, Disagreement 16w, Sequential TS 16w) alongside
           0-label baselines; Panel (b) budget sweep; Panel (c) cold-start Audit-in-BO switch.
  - Fig 5: Five-landscape BO + shift boundary (verified clean).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np

from orx_figstyle import BASELINE, PALETTE, TEXT, save, use_style

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "results"
DATA = REPO / "results"
FIGS = REPO / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

COL_FULL = "#222222"
COL_DIRECT = PALETTE["red"]
COL_MARG = PALETTE["orange"]
COL_WT = PALETTE["cyan"]
COL_UNIF = PALETTE["blue"]
COL_AUDIT = PALETTE["green"]
COL_RRF = PALETTE["purple"]
COL_RAND = BASELINE


def clean_name(landscape: str, oracle: str) -> str:
    l_map = {
        "GFP (2k)": "GFP",
        "NucB (10k)": "NucB",
        "Hydro (10k)": "Hydro",
        "TrpB (5k)": "TrpB",
        "Amylase (601)": "α-Amylase",
    }
    o_map = {
        "ZeroShot-LLR": "Zero-Shot 650M",
        "Ridge(3B)": "ESM-2 3B Ridge",
        "GP-UCB(3B)": "ESM-2 3B GP-UCB",
        "Ridge(esm1v)": "ESM-1v 650M Ridge",
        "Ridge(650M)": "ESM-2 650M Ridge",
        "GP-UCB(650M)": "ESM-2 650M GP-UCB",
    }
    return f"{l_map.get(landscape, landscape)} · {o_map.get(oracle, oracle)}"


def make_fig1(v35: dict):
    rows = v35["exact_wor_audit_10"]
    order_keys = [
        ("NucB (10k)", "ZeroShot-LLR"),
        ("NucB (10k)", "Ridge(3B)"),
        ("GFP (2k)", "Ridge(esm1v)"),
        ("Hydro (10k)", "Ridge(3B)"),
        ("Hydro (10k)", "GP-UCB(3B)"),
        ("TrpB (5k)", "Ridge(650M)"),
        ("TrpB (5k)", "GP-UCB(650M)"),
        ("NucB (10k)", "GP-UCB(3B)"),
        ("Amylase (601)", "Ridge(650M)"),
        ("Amylase (601)", "GP-UCB(650M)"),
    ]
    lookup = {(r["landscape"], r["oracle"]): r for r in rows}
    ordered = [lookup[k] for k in order_keys]

    fig = plt.figure(figsize=(TEXT, 3.76))
    gs = GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.90, 2.86],
        width_ratios=[3.55, 1.15],
        hspace=0.38, wspace=0.14,
        left=0.325, right=0.975, top=0.935, bottom=0.11,
    )

    ax_a = fig.add_axes([0.015, 0.752, 0.97, 0.215])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 24); ax_a.axis("off")
    ax_a.text(0.0, 22.8, "(a)", fontweight="bold", fontsize=8, va="bottom", ha="left", color="#111111")
    ax_a.text(3.8, 22.8, "Screen-then-audit protocol (96-well experimental budget)", fontsize=7.4, va="bottom", ha="left", color="#333333")

    boxes = [
        (0.5, 2.0, 17.5, 17.8, "#F5F6F8", "#9AA5B1", "Candidate pool", "$N$ unlabeled variants\n(no refit labels)"),
        (22.2, 2.0, 23.0, 17.8, "#EEF5FA", COL_UNIF, "1. Fit & freeze $\\tau_1$", "$K_1$ Pass 1 $\\to$ fit $\\hat{f}$, fix $\\tau_1$\n$K_2$ Pass 2 $\\to$ without repl."),
        (49.4, 2.0, 22.2, 17.8, "#EEF5FA", COL_UNIF, "2. Positive-class screen", "Keep shortlist $\\mathcal{S}$ (Prop. 1\n$\\geq 90\\%$ cov.); skip bulk"),
        (75.8, 2.0, 23.7, 17.8, "#ECF7F3", COL_AUDIT, "3. 16-well audit & commit", "8 oracle vs 8 surr.-only\nwells $\\to$ commit 80 wells"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax_a.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=0.9,
        ))
        ax_a.text(x + w / 2, y + h - 4.4, title, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#111111")
        ax_a.text(x + w / 2, y + 6.1, body, ha="center", va="center", fontsize=5.8, color="#333333", linespacing=1.3)

    for x0, x1 in [(18.5, 21.7), (45.7, 48.9), (72.1, 75.3)]:
        ax_a.annotate("", xy=(x1, 10.9), xytext=(x0, 10.9),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color="#555555", lw=0.9))

    ax_b = fig.add_subplot(gs[1, 0])
    ax_s = fig.add_subplot(gs[1, 1], sharey=ax_b)
    ax_b.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 13), textcoords="offset points",
                  ha="left", va="bottom", fontweight="bold", fontsize=8)

    y_pos = np.array([10.5, 9.5, 8.5, 6.8, 5.8, 4.8, 3.8, 2.8, 1.8, 0.8])
    labels = [clean_name(r["landscape"], r["oracle"]) for r in ordered]

    ax_b.axhspan(7.95, 11.15, color="#FDF3EE", alpha=0.65, zorder=0)
    ax_b.axhspan(0.2, 7.45, color="#F3F7FB", alpha=0.55, zorder=0)
    ax_s.axhspan(7.95, 11.15, color="#FDF3EE", alpha=0.65, zorder=0)
    ax_s.axhspan(0.2, 7.45, color="#F3F7FB", alpha=0.55, zorder=0)

    ax_b.text(77.5, 10.72, "Oracle upper tail fails", ha="right", va="top", fontsize=6.0, style="italic", color="#9A3B00")
    ax_b.text(77.5, 1.35, "Oracle carries real\nnonlocal signal", ha="right", va="center", fontsize=6.0, style="italic", color="#005282")

    for yi, r in zip(y_pos, ordered):
        m = r["metrics"]
        vals = [m["h_full"]["mean"], m["h_surr"]["mean"], m["h_rrf"]["mean"], m["h_aud_16"]["mean"]]
        ax_b.plot([min(vals), max(vals)], [yi, yi], color="#A8B2BD", lw=1.15, zorder=2)

    ax_b.scatter([r["metrics"]["h_full"]["mean"] for r in ordered], y_pos, marker="D", s=19, color=COL_FULL, label="Full oracle", zorder=3)
    ax_b.scatter([r["metrics"]["h_surr"]["mean"] for r in ordered], y_pos, marker="^", s=24, color=COL_DIRECT, label="Direct surr.", zorder=4)
    ax_b.scatter([r["metrics"]["h_rrf"]["mean"] for r in ordered], y_pos, marker="s", s=18, facecolors="white",
                 edgecolors=COL_RRF, linewidths=0.95, label="Rank fusion", zorder=4)
    ax_b.scatter([r["metrics"]["h_aud_16"]["mean"] for r in ordered], y_pos, marker="o", s=29, color=COL_AUDIT,
                 edgecolors="white", linewidths=0.55, label="Screen + 16w audit", zorder=5)

    ax_b.set_yticks(y_pos); ax_b.set_yticklabels(labels, fontsize=6.7)
    ax_b.set_ylabel("Landscape & oracle", fontsize=7.2, labelpad=3)
    ax_b.set_xlim(0, 80); ax_b.set_ylim(0.2, 11.2); ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.set_xlabel("Measured active hits per 96-well plate (10-seed mean)", fontsize=7.3)
    ax_b.grid(axis="x", color="#DCE2E8", lw=0.45); ax_b.grid(axis="y", visible=False)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.06, 1.02), ncol=4, fontsize=5.8,
                handletextpad=0.22, columnspacing=0.65, frameon=False)

    saves = [r["metrics"]["save"]["mean"] * 100.0 for r in ordered]
    ax_s.barh(y_pos, saves, height=0.56, color="#8FB7D3", edgecolor=COL_UNIF, linewidth=0.5, zorder=3)
    for yi, sv in zip(y_pos, saves):
        ax_s.text(sv + 3.0, yi, f"{sv:.0f}%", va="center", ha="left", fontsize=6.0, color="#1F3B52")
    ax_s.set_xlim(0, 114); ax_s.set_xticks([0, 50, 100])
    ax_s.set_xlabel("Calls saved (%)", fontsize=7.3)
    ax_s.tick_params(axis="y", left=False, labelleft=False)
    ax_s.spines["left"].set_visible(False)
    ax_s.grid(axis="x", color="#DCE2E8", lw=0.45); ax_s.grid(axis="y", visible=False)

    save(fig, str(FIGS / "fig1_regimes_and_protocol"), formats=("pdf", "png"))


def make_fig2(v3: dict, v35: dict, v4: dict):
    sc = np.load(HERE / "trpb_scatter_data.npz")
    s_ev, t_ev = sc["s_ev"], sc["t_ev"]
    is_top = sc["is_top48"].astype(bool)
    s_cut_mr, s_cut_wp, tau_true = float(sc["s_cut_mr"]), float(sc["s_cut_wp"]), float(sc["tau_true"])

    lu_v3 = {(r["landscape"], r["oracle"], r["mode"]): r for r in v3["strict_conformal_11"]}
    lu_v35 = {(r["landscape"], r["oracle"], r["mode"]): r["metrics"] for r in v35["exact_wor_conformal_11"]}
    lu_fp = {(r["landscape"], r["oracle"], r["mode"]): r for r in v4["fixed_percentile_baseline"]["per_setting"]}

    sel_keys = [
        ("NucB (10k)", "GP-UCB(3B)", "hybrid", "NucB GP-UCB (hyb.)"),
        ("NucB (10k)", "GP-UCB(3B)", "geno_rbf", "NucB GP-UCB (geno)"),
        ("TrpB (5k)", "GP-UCB(650M)", "geno_rbf", "TrpB GP-UCB"),
        ("TrpB (5k)", "Ridge(650M)", "geno_rbf", "TrpB Ridge"),
        ("NucB (10k)", "ZeroShot-LLR", "geno_rbf", "NucB Zero-Shot"),
        ("GFP (2k)", "Ridge(esm1v)", "hybrid", "GFP ESM-1v"),
        ("Amylase (601)", "Ridge(650M)", "geno_rbf", "α-Amylase Ridge"),
    ]
    sel = [(lbl, lu_v35[(l, o, m)], lu_fp[(l, o, m)]) for l, o, m, lbl in sel_keys]

    fig = plt.figure(figsize=(TEXT, 4.35))
    gs_tl = GridSpec(1, 1, figure=fig, left=0.095, right=0.435, top=0.885, bottom=0.545)
    gs_tr = GridSpec(1, 1, figure=fig, left=0.665, right=0.985, top=0.885, bottom=0.545)
    gs_bot = GridSpec(1, 2, figure=fig, wspace=0.28, left=0.095, right=0.985, top=0.405, bottom=0.10)

    ax_a = fig.add_subplot(gs_tl[0, 0])
    ax_b = fig.add_subplot(gs_tr[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    ax_a.scatter(s_ev[~is_top], t_ev[~is_top], s=2.8, color="#8D99AE", alpha=0.24, edgecolors="none", rasterized=True, zorder=2)
    ax_a.scatter(s_ev[is_top], t_ev[is_top], s=13.0, color=COL_DIRECT, edgecolors="#111111", linewidths=0.35, zorder=5)

    xmin, xmax = -0.095, max(s_ev.max(), s_cut_mr) + 0.025
    ymin, ymax = np.percentile(t_ev, 0.2), t_ev.max() + 0.06
    ax_a.set_xlim(xmin, xmax); ax_a.set_ylim(ymin, ymax)
    ax_a.axvspan(s_cut_wp, xmax, color=COL_UNIF, alpha=0.07, zorder=1)
    ax_a.axhline(tau_true, color=BASELINE, ls=":", lw=0.85, zorder=3)
    ax_a.axvline(s_cut_mr, color=COL_MARG, ls="--", lw=1.15, zorder=4)
    ax_a.axvline(s_cut_wp, color=COL_UNIF, ls="-", lw=1.15, zorder=4)
    ax_a.text(xmax - 0.01, tau_true - 0.025, "True top-48", fontsize=5.7, color="#4A5568", va="top", ha="right")
    ax_a.annotate("Pos-class\ncutoff\n(98% rec.)", xy=(s_cut_wp, 0.72), xytext=(-0.088, 0.72),
                  fontsize=5.5, color=COL_UNIF, fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=COL_UNIF, lw=0.75))
    ax_a.annotate("Marginal\ncutoff\n(42% rec.)", xy=(s_cut_mr, 0.76), xytext=(0.142, 0.76),
                  fontsize=5.5, color="#A86400", fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=COL_MARG, lw=0.75))
    ax_a.set_xlabel("Surrogate score (genotype RBF)", fontsize=7.0)
    ax_a.set_ylabel("Oracle score (TrpB GP-UCB)", fontsize=7.0)
    ax_a.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax_a.grid(axis="both", color="#E5E9EF", lw=0.4)
    ax_a.annotate("(a)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_a.annotate("TrpB right-tail compression", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.8, color="#333333")

    # --- Panel (b): Calibrated coverage at nominal alpha=0.10 vs Marginal AND Fixed-Percentile (FP40) ---
    y = np.arange(len(sel))[::-1]
    lbls = [s[0] for s in sel]
    mr = [s[1]["mr_pos_cov"]["mean"] * 100 for s in sel]
    fp = [s[2]["fp40_cov"]["mean"] * 100 for s in sel]
    up = [s[1]["up_pos_cov"]["mean"] * 100 for s in sel]
    up_se = [s[1]["up_pos_cov"]["sem"] * 100 for s in sel]

    ax_b.axvline(90, color=BASELINE, ls="--", lw=0.85, zorder=1)
    ax_b.text(88.0, -0.48, "90%", ha="right", va="bottom", fontsize=5.5, color="#555555")
    for yi, m_v, f_v, u_v in zip(y, mr, fp, up):
        ax_b.plot([min(m_v, f_v, u_v), max(m_v, f_v, u_v)], [yi, yi], color="#C5CED6", lw=1.0, zorder=2)

    ax_b.scatter(mr, y, marker="s", s=19, color=COL_MARG, label="Marginal residual", zorder=3)
    ax_b.scatter(fp, y, marker="D", s=19, facecolors="white", edgecolors=COL_RRF, linewidths=1.0, label="Fixed top-40%", zorder=4)
    ax_b.errorbar(up, y, xerr=up_se, fmt="o", ms=4.5, color=COL_UNIF, markeredgecolor="white",
                  markeredgewidth=0.45, ecolor=COL_UNIF, elinewidth=0.85, capsize=1.5,
                  label="Uniform pos-class (Prop. 1)", zorder=5)

    ax_b.set_yticks(y); ax_b.set_yticklabels(lbls, fontsize=6.3)
    ax_b.set_ylabel("Oracle setting", fontsize=6.9, labelpad=2)
    ax_b.set_xlim(0, 105); ax_b.set_ylim(-0.6, len(sel) - 0.35); ax_b.set_xticks([0, 30, 60, 90])
    ax_b.set_xlabel("Tail coverage $P(S \\mid t \\geq \\tau_1)$ (%)", fontsize=7.0)
    ax_b.grid(axis="x", color="#E5E9EF", lw=0.4); ax_b.grid(axis="y", visible=False)
    ax_b.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_b.annotate("Nominal $\\alpha=0.10$ calibration", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color="#333333")

    pareto_specs = [
        (ax_c, ("TrpB (5k)", "GP-UCB(650M)", "geno_rbf"), "(c)", "TrpB GP-UCB: tight upper tail", (45, 102), (0, 92)),
        (ax_d, ("NucB (10k)", "GP-UCB(3B)", "hybrid"), "(d)", "NucB GP-UCB: bulk leakage", (45, 102), (0, 82)),
    ]
    for ax, key, ltr, sub, xlim, ylim in pareto_specs:
        par = lu_v3[key]["pareto"]
        alphas_sorted = sorted(par.keys(), key=float)
        for mk, col, ls, lw, k_rec, k_save, zo in [
            ("s", COL_MARG, "-.", 1.05, "mr_rec", "mr_save", 3),
            ("^", COL_WT, "--", 1.15, "wp_rec", "wp_save", 4),
            ("o", COL_UNIF, "-", 1.35, "up_rec", "up_save", 5),
        ]:
            xs = [par[a][k_rec] * 100 for a in alphas_sorted]
            ys = [par[a][k_save] * 100 for a in alphas_sorted]
            ax.plot(xs, ys, color=col, ls=ls, lw=lw, marker=mk, ms=3.0, zorder=zo)
            x10, y10 = par["0.1"][k_rec] * 100, par["0.1"][k_save] * 100
            if xlim[0] <= x10 <= xlim[1]:
                ax.scatter([x10], [y10], s=32, facecolors="none", edgecolors="#111111", linewidths=0.8, zorder=6)

        ax.axvline(95.0, color=BASELINE, ls=":", lw=0.8, zorder=1)
        ax.text(94.3, ylim[1] - 3.5, "95%", ha="right", va="top", fontsize=5.5, color="#555555")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_xticks([50, 65, 80, 95])
        ax.set_xlabel("Realized top-48 recall (%)", fontsize=7.0)
        ax.set_ylabel("Total oracle calls saved (%)", fontsize=7.0)
        ax.grid(axis="both", color="#E5E9EF", lw=0.4)
        ax.annotate(ltr, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.7, color="#333333")

    ax_c.text(48, 22, "Pos-class beats marginal\n+47 pp at 95% recall;\nWeighted +7 pp vs Unif.", fontsize=5.4, color="#005282",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F2F8FC", ec="#B8D4E8", lw=0.5))
    ax_d.text(48, 12, "Uniform beats marginal\n+20 pp & Weighted +5–11 pp\n(bulk leakage: $w_{\\mathrm{lo}}=1.6$)", fontsize=5.3, color="#005282",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F2F8FC", ec="#B8D4E8", lw=0.5))

    handles, leg_labels = ax_b.get_legend_handles_labels()
    wt_h = plt.Line2D([], [], marker="^", ls="--", ms=4.2, color=COL_WT, lw=1.1, label="Weighted pos-class")
    ring_h = plt.Line2D([], [], marker="o", ls="none", ms=4.5, markerfacecolor="none", markeredgecolor="#111111", markeredgewidth=0.8, label="$\\alpha=0.10$ point")
    fig.legend(
        handles + [wt_h, ring_h], leg_labels + ["Weighted pos-class", "$\\alpha=0.10$"],
        loc="upper center", bbox_to_anchor=(0.51, 0.996),
        ncol=5, fontsize=5.3, handletextpad=0.2, columnspacing=0.45, frameon=False,
    )

    save(fig, str(FIGS / "fig2_tail_conformal"), formats=("pdf", "png"))


def make_fig3(v4: dict):
    """Upgraded 2x2 Mechanism Figure:
      (a) Fixed mutation-count strata on Nuclease B (wins 9/11)
      (b) Top-48 mutation frequency vs active rate + Pfam PF14040 consensus traps
      (c) NEW: Causal regularization sweep (lambda 1e-6..1e2): traps plunge 33->3 as hits surge 14.5->54.7!
      (d) NEW: Cross-landscape Library Frequency Prior vs Full Oracle (NucB 71 vs Hydro 0, TrpB 2, Amyl 6, GFP 12)!
    """
    mech = json.loads((DATA / "nucb_llr_mechanism_10seed.json").read_text())
    strata = mech["strata"]

    mut_map = {}
    for m in mech["top_llr_muts"]:
        mut_map[m["mut"]] = dict(mut=m["mut"], freq=m["pool_freq_pct"], active=m["active_pct"], dead=m["dead_pct"], llr=m["avg_in_top48"], surr=0.0)
    for m in mech["top_surr_muts"]:
        if m["mut"] in mut_map:
            mut_map[m["mut"]]["surr"] = m["avg_in_top48"]
        else:
            mut_map[m["mut"]] = dict(mut=m["mut"], freq=m["pool_freq_pct"], active=m["active_pct"], dead=m["dead_pct"], llr=0.0, surr=m["avg_in_top48"])
    muts = list(mut_map.values())

    fig = plt.figure(figsize=(TEXT, 4.15))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.36, left=0.09, right=0.92, top=0.925, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel (a): Fixed mutation-count strata ---
    ms = np.array([s["mut_cnt"] for s in strata])
    llr_h = np.array([s["llr_h24"] for s in strata])
    sur_h = np.array([s["surr_h24"] for s in strata])
    rand_h = np.array([s["base_hr"] * 24.0 for s in strata])

    ax_a.fill_between(ms, llr_h, sur_h, where=(sur_h >= llr_h), interpolate=True, color=COL_AUDIT, alpha=0.15, zorder=1)
    ax_a.plot(ms, rand_h, color=BASELINE, ls=":", lw=0.85, label="Random", zorder=2)
    ax_a.plot(ms, llr_h, color=COL_FULL, ls="--", marker="s", ms=2.6, lw=1.05, label="ESM-2 650M LLR", zorder=3)
    ax_a.plot(ms, sur_h, color=COL_AUDIT, ls="-", marker="o", ms=2.8, lw=1.25, label="Distilled surrogate", zorder=4)
    ax_a.set_xlim(1.6, 12.4); ax_a.set_ylim(0, 23.0); ax_a.set_yticks([0, 5, 10, 15, 20]); ax_a.set_xticks([2, 4, 6, 8, 10, 12])
    ax_a.set_xlabel("Mutation count $m$ (fixed)", fontsize=7.0)
    ax_a.set_ylabel("Active hits / top-24", fontsize=7.0)
    ax_a.legend(loc="upper left", fontsize=5.5, handlelength=1.35, labelspacing=0.2, frameon=False)
    ax_a.annotate("(a)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_a.annotate("Fixed-$m$ strata (wins 9/11)", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color="#333333")

    # --- Panel (b): Top-48 mutations & Pfam PF14040 ---
    ax_b.set_xscale("log")
    ax_b.axhline(22.3, color=BASELINE, ls="--", lw=0.8, zorder=1)
    ax_b.text(30.0, 20.5, "Pool mean 22.3%", ha="right", va="top", fontsize=5.4, color="#555555")
    ax_b.axhspan(-4.5, 15.0, xmin=0.0, xmax=0.47, color="#FDECE6", alpha=0.55, zorder=0)
    ax_b.text(0.35, 16.5, "Pfam cons. traps", fontsize=5.4, style="italic", color="#A33A00", ha="left", va="bottom")

    for m in muts:
        col = COL_DIRECT if m["llr"] > m["surr"] else COL_UNIF
        size = 15 + 2.2 * max(m["llr"], m["surr"])
        ax_b.scatter(m["freq"], m["active"], s=size, color=col, alpha=0.88, edgecolors="#111111", linewidths=0.45, zorder=4)

    ann_spec = {
        "S114P": (0.51, 0.0, (5, -2.0), "left", "top", COL_DIRECT, "S114P (73% Pfam)"),
        "E69D":  (0.84, 10.7, (6.5, 2.5), "left", "center", COL_DIRECT, "E69D (78% Pfam)"),
        "N129S": (1.80, 8.3, (6.5, 0.5), "left", "center", COL_DIRECT, "N129S"),
        "Y36I":  (1.32, 6.1, (6.0, -5.5), "left", "top", "#4A5568", "Y36I"),
        "A63S":  (5.71, 38.4, (-7, 2), "right", "bottom", "#333333", "A63S"),
        "Q78A":  (8.93, 38.1, (-2, 6.5), "right", "bottom", COL_UNIF, "Q78A"),
        "A63P":  (14.03, 37.5, (4, 6.5), "left", "bottom", COL_UNIF, "A63P"),
        "M99V":  (21.42, 34.0, (0, -8.5), "center", "top", COL_UNIF, "M99V"),
        "D64S":  (7.07, 33.5, (-8, -1), "right", "center", COL_UNIF, "D64S"),
    }
    for key, (fx, ay, dxy, ha, va, col, txt_s) in ann_spec.items():
        ax_b.annotate(txt_s, xy=(fx, ay), xytext=dxy, textcoords="offset points",
                      fontsize=5.2, fontweight="bold" if key in ("S114P", "E69D", "A63P", "Q78A") else "normal",
                      color=col, ha=ha, va=va)
    ax_b.set_xlim(0.32, 35.0); ax_b.set_ylim(-5.5, 48.0); ax_b.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax_b.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax_b.set_xlabel("Library frequency (%, log)", fontsize=7.0)
    ax_b.set_ylabel("Active rate (%)", fontsize=7.0)
    ax_b.grid(axis="both", color="#E5E9EF", lw=0.4)
    h_llr = plt.Line2D([], [], marker="o", ls="none", ms=4.0, color=COL_DIRECT, markeredgecolor="#111", markeredgewidth=0.4, label="LLR-enriched")
    h_sur = plt.Line2D([], [], marker="o", ls="none", ms=4.0, color=COL_UNIF, markeredgecolor="#111", markeredgewidth=0.4, label="Surr.-enriched")
    ax_b.legend(handles=[h_llr, h_sur], loc="upper left", fontsize=5.3, handletextpad=0.2, labelspacing=0.2, frameon=False)
    ax_b.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_b.annotate("NucB top-48 & Pfam PF14040", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color="#333333")

    # --- Panel (c): Causal Regularization Sweep (lambda -> hits/96 & trap count in top-48) ---
    lams = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    ls_data = v4["nucb_mechanism_ablations"]["lambda_sweep"]
    tr_data = v4["nucb_traps_verified"]["lambda_sweep_traps48"]
    h_m = np.array([ls_data[str(l)]["hits96"]["mean"] for l in lams])
    h_se = np.array([ls_data[str(l)]["hits96"]["sem"] for l in lams])
    t_m = np.array([tr_data[str(l)] for l in lams])

    ax_c.set_xscale("log")
    ax_c.axhline(14.5, color=COL_FULL, ls=":", lw=0.85, zorder=1)
    ax_c.text(1.1e-6, 16.0, "Full LLR (14.5 hits, 33 traps)", ha="left", va="bottom", fontsize=5.2, color="#444444")
    ax_c.fill_between(lams, h_m - h_se, h_m + h_se, color=COL_AUDIT, alpha=0.16, lw=0, zorder=2)
    l1, = ax_c.plot(lams, h_m, color=COL_AUDIT, marker="o", ms=3.0, lw=1.35, label="Active hits / 96", zorder=4)
    ax_c.set_ylim(8, 66); ax_c.set_yticks([15, 30, 45, 60])
    ax_c.set_xlabel("Ridge regularization $\\lambda$ (log)", fontsize=7.0)
    ax_c.set_ylabel("Active hits / 96", fontsize=7.0, color="#006B4E")
    ax_c.tick_params(axis="y", colors="#006B4E")
    ax_c.grid(axis="x", color="#E5E9EF", lw=0.4)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    l2, = ax_c2.plot(lams, t_m, color=COL_DIRECT, ls="--", marker="s", ms=2.6, lw=1.15, label="Traps / top-48", zorder=3)
    ax_c2.set_ylim(0, 16); ax_c2.set_yticks([0, 4, 8, 12])
    ax_c2.set_ylabel("Trap muts / 48", fontsize=6.7, color="#A33A00", labelpad=2)
    ax_c2.tick_params(axis="y", colors="#A33A00", labelsize=6.0)

    ax_c.legend([l1, l2], ["Active hits / 96", "Trap muts / 48"], loc="upper left", fontsize=5.2, handlelength=1.25, frameon=False)
    ax_c.annotate("(c)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_c.annotate("Diagnostic $\\lambda$ ablation", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color="#333333")

    # --- Panel (d): Cross-Landscape Library Frequency Prior vs Full Oracle ---
    fc = v4["freq_prior_cross_landscape"]
    items = [
        ("NucB\nZero-Shot", fc["NucB (10k) Zero-Shot"]),
        ("Hydro\n3B Ridge", fc["Hydro (10k) 3B Ridge"]),
        ("TrpB\nGP-UCB", fc["TrpB (5k) 650M GP-UCB"]),
        ("GFP\nESM-1v", fc["GFP (2k) ESM-1v Ridge"]),
        ("α-Amyl.\nRidge", fc["Amylase (601) 650M Ridge"]),
    ]
    x = np.arange(len(items)); w = 0.35
    fp_v = [it[1]["freq_prior_hits96"] for it in items]
    fo_v = [it[1]["full_oracle_hits96"] for it in items]

    ax_d.bar(x - w / 2, fp_v, width=w, color=COL_DIRECT, edgecolor="#111111", lw=0.45, label="Library freq. prior", zorder=3)
    ax_d.bar(x + w / 2, fo_v, width=w, color=COL_FULL, edgecolor="#111111", lw=0.45, label="Full PLM oracle", zorder=3)
    for xi, fv, ov in zip(x, fp_v, fo_v):
        ax_d.text(xi - w / 2, fv + 1.8, f"{fv:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#A33A00")
        ax_d.text(xi + w / 2, ov + 1.8, f"{ov:.0f}", ha="center", va="bottom", fontsize=5.3, color="#222222")

    ax_d.set_xticks(x); ax_d.set_xticklabels([it[0] for it in items], fontsize=5.6)
    ax_d.set_ylim(0, 86); ax_d.set_yticks([0, 20, 40, 60, 80])
    ax_d.set_ylabel("Active hits / 96", fontsize=7.0)
    ax_d.grid(axis="y", color="#E5E9EF", lw=0.4)
    ax_d.legend(loc="upper right", fontsize=5.2, handlelength=1.0, frameon=False)
    ax_d.annotate("(d)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.8)
    ax_d.annotate("Freq. prior fails off-NucB", xy=(0, 1), xycoords="axes fraction", xytext=(16, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color="#333333")

    save(fig, str(FIGS / "fig3_mechanism_traps"), formats=("pdf", "png"))


def make_fig4_audit(v35: dict, v4: dict, v41c: dict):
    arows = v35["exact_wor_audit_10"]
    agg16 = v4["audit_adaptive_baselines"]["aggregate_10"]

    def stats(hk, rk):
        return (
            float(np.mean([r["metrics"][hk]["mean"] for r in arows])),
            float(np.mean([r["metrics"][rk]["mean"] for r in arows])),
            float(np.max([r["metrics"][rk]["mean"] for r in arows])),
        )

    s_full = stats("h_full", "reg_full")
    s_surr = stats("h_surr", "reg_surr")
    s_scr = stats("h_screen", "reg_screen")
    s_50 = stats("h_50", "reg_50")
    s_rrf = stats("h_rrf", "reg_rrf")
    aud_pts = [(w, stats(f"h_aud_{w}", f"reg_aud_{w}")) for w in (4, 8, 16, 24)]

    nucb_bo = v35["audit_in_bo_campaigns"][0]["policies"]

    fig = plt.figure(figsize=(TEXT, 2.46))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.10, 0.96, 1.12],
                  wspace=0.36, left=0.098, right=0.985, top=0.835, bottom=0.205)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # --- Panel (a): 96-well policy frontier INCLUDING 16-well adaptive baselines! ---
    ax_a.scatter([agg16["sup_seq16"]["worst_reg"]], [agg16["sup_seq16"]["mean_hits"]], marker="x", s=26, color="#7F7F7F", linewidths=1.2, zorder=3)
    ax_a.scatter([agg16["sup_rank16"]["worst_reg"]], [agg16["sup_rank16"]["mean_hits"]], marker="v", s=23, color="#6C757D", zorder=3)
    ax_a.scatter([s_surr[2]], [s_surr[0]], marker="^", s=28, color=COL_DIRECT, zorder=4)
    ax_a.scatter([s_full[2]], [s_full[0]], marker="D", s=24, color=COL_FULL, zorder=4)
    ax_a.scatter([s_rrf[2]], [s_rrf[0]], marker="s", s=24, facecolors="white", edgecolors=COL_RRF, linewidths=1.0, zorder=4)
    bma_rrf = v41c["bma_and_non_nucb"]["summary_10_canonical"]["bma_rrf"]
    ax_a.scatter([bma_rrf["worst_reg"]], [bma_rrf["mean_hits"]], marker="P", s=26, color="#8C564B", zorder=4)
    ax_a.scatter([agg16["ts16"]["worst_reg"]], [agg16["ts16"]["mean_hits"]], marker="*", s=42, color=COL_UNIF, zorder=5)
    ax_a.scatter([agg16["dis16"]["worst_reg"]], [agg16["dis16"]["mean_hits"]], marker="o", s=34, color=COL_AUDIT, edgecolors="#111111", linewidths=0.65, zorder=6)

    ax_a.annotate("Sup-seq\n16w", xy=(agg16["sup_seq16"]["worst_reg"], agg16["sup_seq16"]["mean_hits"]), xytext=(0, 6), textcoords="offset points",
                  ha="center", va="bottom", fontsize=5.1, color="#555555", linespacing=1.05)
    ax_a.annotate("Sup-rank\n16w", xy=(agg16["sup_rank16"]["worst_reg"], agg16["sup_rank16"]["mean_hits"]), xytext=(-1, 6), textcoords="offset points",
                  ha="center", va="bottom", fontsize=5.1, color="#555555", linespacing=1.05)
    ax_a.annotate("Direct", xy=(s_surr[2], s_surr[0]), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=5.1, color=COL_DIRECT)
    ax_a.annotate("Full", xy=(s_full[2], s_full[0]), xytext=(0, -8), textcoords="offset points", ha="center", va="top", fontsize=5.1, color=COL_FULL)
    ax_a.annotate("RRF", xy=(s_rrf[2], s_rrf[0]), xytext=(2, -7), textcoords="offset points", ha="left", va="top", fontsize=5.1, color="#8A3E69")
    ax_a.annotate("TS / Audit / BMA", xy=(agg16["dis16"]["worst_reg"], agg16["dis16"]["mean_hits"]), xytext=(6, 4), textcoords="offset points",
                  ha="left", va="bottom", fontsize=5.2, fontweight="bold", color="#006B4E")

    ax_a.set_xlim(0.5, 42.5); ax_a.set_ylim(28.5, 43.2)
    ax_a.set_xticks([0, 10, 20, 30, 40])
    ax_a.set_xlabel("Worst regret (10 reg.)", fontsize=6.7)
    ax_a.set_ylabel("Mean hits / 96", fontsize=6.7)
    ax_a.grid(axis="both", color="#E5E9EF", lw=0.4)
    ax_a.annotate("(a)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.6)
    ax_a.annotate("0w & 16w baselines", xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.3, color="#333333")

    # --- Panel (b): Audit budget sweep ---
    ws = np.array([0, 4, 8, 16, 24])
    worst_r = np.array([s_scr[2]] + [p[1][2] for p in aud_pts])
    mean_r = np.array([s_scr[1]] + [p[1][1] for p in aud_pts])

    ax_b.axhline(s_50[2], color=COL_MARG, ls=":", lw=0.85, zorder=1)
    ax_b.axhline(s_rrf[2], color=COL_RRF, ls="--", lw=0.85, zorder=1)
    ax_b.text(24.0, s_50[2] + 0.7, "50/50", ha="right", va="bottom", fontsize=5.2, color="#A86400")
    ax_b.text(24.0, s_rrf[2] - 0.8, "RRF", ha="right", va="top", fontsize=5.2, color="#8A3E69")

    mm = v41c["audit_error_theory"]["minimax_bounds"]
    mm_ws = np.array([4, 8, 16, 24])
    mm_vals = np.array([mm["m2_2m4"]["minimax_regret_dp_le_050"], mm["m4_2m8"]["minimax_regret_dp_le_050"],
                        mm["m8_2m16"]["minimax_regret_dp_le_050"], mm["m12_2m24"]["minimax_regret_dp_le_050"]])
    ax_b.plot(mm_ws, mm_vals, color="#444444", ls="--", marker="^", ms=2.5, lw=1.0, label="Minimax bound", zorder=3)
    ax_b.plot(ws, worst_r, color=COL_DIRECT, ls="-", marker="o", ms=3.2, lw=1.25, label="Emp. worst", zorder=4)
    ax_b.plot(ws, mean_r, color=COL_UNIF, ls="-", marker="s", ms=2.7, lw=1.1, label="Emp. mean", zorder=4)
    ax_b.plot([16, 16], [0, 17.0], color=COL_AUDIT, ls=":", lw=0.85, zorder=2)

    ax_b.set_xlim(-1.0, 25.5); ax_b.set_ylim(0, 26.0); ax_b.set_xticks([0, 4, 8, 16, 24])
    ax_b.set_xlabel("Audit wells $2m$ / 96", fontsize=6.7)
    ax_b.set_ylabel("Regret (hits)", fontsize=6.7)
    ax_b.legend(loc="upper right", fontsize=5.1, handlelength=1.2, labelspacing=0.18,
                frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    ax_b.grid(axis="y", color="#E5E9EF", lw=0.4)
    ax_b.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.6)
    ax_b.annotate("Audit budget sweep", xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.3, color="#333333")

    # --- Panel (c): Audit-in-BO switch ---
    rds = np.arange(1, 6)
    bo_styles = [
        ("screen_audit_bo", "Screen + audit BO", COL_AUDIT, "-", 1.5, "o", 5),
        ("full_oracle", "Full oracle", COL_FULL, "--", 1.15, None, 4),
        ("rrf_static", "Static RRF", COL_RRF, "-.", 1.05, None, 3),
        ("direct_swap", "Direct swap", COL_DIRECT, ":", 1.15, None, 3),
    ]
    m_aud = np.array(nucb_bo["screen_audit_bo"]["cum_traj_mean"])
    se_aud = np.array(nucb_bo["screen_audit_bo"]["cum_traj_sem"])
    ax_c.fill_between(rds, m_aud - se_aud, m_aud + se_aud, color=COL_AUDIT, alpha=0.15, lw=0, zorder=1)
    for pk, lbl, col, ls, lw, mk, zo in bo_styles:
        tr = np.array(nucb_bo[pk]["cum_traj_mean"])
        ax_c.plot(rds, tr, color=col, ls=ls, lw=lw, marker=mk, ms=2.8 if mk else 0, label=lbl, zorder=zo)

    ax_c.axvline(1.5, color="#9AA5B1", ls=":", lw=0.8, zorder=1)
    ax_c.text(1.62, 232, "R1: 90% surr.\nR2–5: 83% GP", ha="left", va="top", fontsize=5.0,
              color="#006B4E", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", fc="#ECF7F3", ec="#A8D5C5", lw=0.45))

    ax_c.set_xlim(0.85, 5.15); ax_c.set_ylim(0, 265); ax_c.set_xticks([1, 2, 3, 4, 5]); ax_c.set_yticks([0, 80, 160, 240])
    ax_c.set_xlabel("Campaign round (96w/rd)", fontsize=6.7)
    ax_c.set_ylabel("Cumul. active hits", fontsize=6.7)
    ax_c.legend(loc="lower right", fontsize=5.0, handlelength=1.25, labelspacing=0.18,
                frameon=True, facecolor="white", edgecolor="#E5E5E5", framealpha=0.92)
    ax_c.grid(axis="y", color="#E5E9EF", lw=0.4)
    ax_c.annotate("(c)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.6)
    ax_c.annotate("Audit-in-BO switch", xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.3, color="#333333")

    save(fig, str(FIGS / "fig4_audit_baselines"), formats=("pdf", "png"))


def make_fig5_bo():
    bo = json.loads((HERE / "v3_bo_strict.json").read_text())
    nice_bo = {
        "TrpB (5k, 650M)": ("TrpB (650M)", "1.5× calls"),
        "Amylase (3k, 650M)": ("α-Amylase (650M)", "1.3× (abst.)"),
        "IRED (4.4k, 650M)": ("IRED (650M)", "1.1× (abst.)"),
        "Hydro Core (5k, 3B)": ("Hydro Core (3B)", "2.9× calls"),
        "Nuclease B (5k, 3B)": ("Nuclease B (3B)", "2.1× calls"),
    }

    fig = plt.figure(figsize=(TEXT, 3.60))
    gs = GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38, left=0.095, right=0.985, top=0.805, bottom=0.115)
    rounds = np.arange(1, 6)

    styles = [
        ("full_oracle", "Full oracle", COL_FULL, "-", 1.35, None, 4),
        ("unif_pos_cf", "Uniform pos-class (default)", COL_UNIF, "-", 1.45, "o", 5),
        ("wt_pos_cf", "Weighted pos-class", COL_WT, "--", 1.05, None, 3),
        ("marg_res_cf", "Marginal residual", COL_MARG, "-.", 1.0, None, 3),
        ("direct_swap", "Direct surrogate", COL_DIRECT, ":", 1.15, None, 3),
        ("random", "Random", COL_RAND, ":", 0.85, None, 2),
    ]

    axes_bo = []
    for idx, item in enumerate(bo):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c])
        axes_bo.append(ax)
        pols = item["policies"]

        for key, col, alp in [("full_oracle", "#888888", 0.14), ("unif_pos_cf", COL_UNIF, 0.16)]:
            m = np.array(pols[key]["traj_mean"]) * 100.0
            se = np.array(pols[key]["traj_sem"]) * 100.0
            ax.fill_between(rounds, m - se, m + se, color=col, alpha=alp, lw=0, zorder=1)

        for key, lbl, col, ls, lw, mk, zo in styles:
            m = np.array(pols[key]["traj_mean"]) * 100.0
            ax.plot(rounds, m, color=col, ls=ls, lw=lw, marker=mk, ms=2.6 if mk else 0, label=lbl, zorder=zo)

        title_short, sp_str = nice_bo[item["landscape"]]
        letter = chr(ord("a") + idx)
        ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.6)
        ax.annotate(title_short, xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.6, color="#222222")
        ax.text(0.04, 0.93, sp_str, transform=ax.transAxes, ha="left", va="top", fontsize=5.6, fontweight="bold", color=COL_UNIF,
                bbox=dict(boxstyle="round,pad=0.2", fc="#EEF5FA", ec="#B8D4E8", lw=0.5))
        ax.set_xlim(0.85, 5.15); ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("BO round", fontsize=6.7, labelpad=2); ax.set_ylabel("Top-5% cov. (%)", fontsize=6.7, labelpad=2)
        ax.grid(axis="y", color="#E5E9EF", lw=0.4)

    ax_f = fig.add_subplot(gs[1, 2])
    shifts = [("TrpB\nDisj. pos.", 85.8, 70.8), ("Hydro\nOrder", 99.2, 100.0), ("NucB\nShared", 97.5, 97.9)]
    xs = np.arange(len(shifts)); bw = 0.34
    ax_f.axhline(90.0, color=BASELINE, ls="--", lw=0.8, zorder=1)
    ax_f.bar(xs - bw/2, [s[1] for s in shifts], width=bw, color=COL_UNIF, edgecolor="#111111", lw=0.45, label="In-library cal.", zorder=3)
    ax_f.bar(xs + bw/2, [s[2] for s in shifts], width=bw, color=COL_DIRECT, edgecolor="#111111", lw=0.45, label="Shifted cal.", zorder=3)
    ax_f.text(0 + bw/2 + 0.08, 70.8 + 4.0, "−15 pp", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#A33A00", bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.85))
    ax_f.text(1 + bw/2, 100.0 + 3.0, "−53 pp\nskip", ha="center", va="bottom", fontsize=5.2, color="#444444", linespacing=1.05)
    ax_f.text(2 + bw/2, 97.9 + 3.0, "+0.4", ha="center", va="bottom", fontsize=5.4, color="#333333")
    ax_f.set_xticks(xs); ax_f.set_xticklabels([s[0] for s in shifts], fontsize=5.8)
    ax_f.set_ylim(0, 130); ax_f.set_yticks([0, 30, 60, 90]); ax_f.set_ylabel("Top-48 recall (%)", fontsize=6.7, labelpad=2)
    ax_f.legend(loc="lower right", fontsize=5.2, handlelength=0.9, labelspacing=0.18, frameon=True, facecolor="white", edgecolor="#E0E0E0", framealpha=0.94)
    ax_f.annotate("(f)", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontweight="bold", fontsize=7.6)
    ax_f.annotate("Shift boundary", xy=(0, 1), xycoords="axes fraction", xytext=(15, 5), textcoords="offset points", ha="left", va="bottom", fontsize=6.6, color="#222222")

    handles, leg_labels = axes_bo[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=3, fontsize=6.1, handlelength=1.55, columnspacing=0.95, frameon=False)
    save(fig, str(FIGS / "fig5_bo_and_shift"), formats=("pdf", "png"))


def main():
    use_style("sans")
    v3 = json.loads((HERE / "v3_master.json").read_text())
    v35 = json.loads((HERE / "v35_upgrades.json").read_text())
    v4 = json.loads((HERE / "v4_rsc_suite.json").read_text())
    v41c = json.loads((HERE / "v41_cpu_stats.json").read_text())
    make_fig1(v35)
    make_fig2(v3, v35, v4)
    make_fig3(v4)
    make_fig4_audit(v35, v4, v41c)
    make_fig5_bo()
    print("All 5 v4.0 figures generated!")


if __name__ == "__main__":
    main()
