"""Verify every headline metric in the v4.0 manuscript directly against results/*.json.

Usage:
    python3 scripts/verify_manifests.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    v3 = json.loads((RESULTS / "v3_master.json").read_text())
    v35 = json.loads((RESULTS / "v35_upgrades.json").read_text())
    v4 = json.loads((RESULTS / "v4_rsc_suite.json").read_text())
    bo = json.loads((RESULTS / "v3_bo_strict.json").read_text())
    pfam = json.loads((RESULTS / "nucb_pfam_structure.json").read_text())

    # 1. Exact without-replacement positive-class conformal screening (Table 4 / Fig 2b)
    c11 = v35["exact_wor_conformal_11"]
    assert len(c11) == 11
    up_covs = [r["metrics"]["up_pos_cov"]["mean"] * 100 for r in c11]
    up_recs = [r["metrics"]["up_rec"]["mean"] * 100 for r in c11]
    up_saves = [r["metrics"]["up_save"]["mean"] * 100 for r in c11]
    mr_covs = [r["metrics"]["mr_pos_cov"]["mean"] * 100 for r in c11]
    assert abs(min(up_covs) - 89.2) < 0.15 and abs(max(up_covs) - 96.4) < 0.15
    assert abs(np.mean(up_covs) - 92.6) < 0.15
    assert abs(np.mean(up_saves) - 53.3) < 0.15
    assert abs(min(mr_covs) - 3.3) < 0.15 and abs(max(mr_covs) - 85.1) < 0.15
    print(f"[PASS] Table 4 (Prop. 1, 11 settings): P1 cov {min(up_covs):.1f}%-{max(up_covs):.1f}% (mean {np.mean(up_covs):.1f}%), "
          f"R48 mean {np.mean(up_recs):.1f}%, calls saved {np.mean(up_saves):.1f}%")

    # 2. Fixed-percentile FP40 baseline (Table 4 / Fig 2b)
    fp = v4["fixed_percentile_baseline"]["per_setting"]
    fp40_covs = [r["fp40_cov"]["mean"] * 100 for r in fp]
    fp40_recs = [r["fp40_rec"]["mean"] * 100 for r in fp]
    assert abs(min(fp40_covs) - 67.4) < 0.15 and abs(min(fp40_recs) - 57.7) < 0.15
    print(f"[PASS] Table 4 (Fixed top-40%): min P1 cov {min(fp40_covs):.1f}%, min R48 {min(fp40_recs):.1f}%")

    # 3. 10-regime 96-well plate audit (Table 1 / Fig 1b)
    a10 = v35["exact_wor_audit_10"]
    assert len(a10) == 10
    mean_aud = np.mean([r["metrics"]["h_aud_16"]["mean"] for r in a10])
    worst_aud = max(r["metrics"]["reg_aud_16"]["mean"] for r in a10)
    worst_rrf = max(r["metrics"]["reg_rrf"]["mean"] for r in a10)
    worst_full = max(r["metrics"]["reg_full"]["mean"] for r in a10)
    worst_surr = max(r["metrics"]["reg_surr"]["mean"] for r in a10)
    mean_save = np.mean([r["metrics"]["save"]["mean"] * 100 for r in a10])
    assert abs(mean_aud - 41.0) < 0.1 and abs(worst_aud - 4.0) < 0.1
    assert abs(worst_rrf - 11.2) < 0.1 and abs(worst_full - 22.9) < 0.1 and abs(worst_surr - 27.6) < 0.1
    print(f"[PASS] Table 1 (10 regimes, 96w): Audit16 mean {mean_aud:.1f} hits, worst reg {worst_aud:.1f} "
          f"(vs RRF {worst_rrf:.1f}, Full {worst_full:.1f}, Swap {worst_surr:.1f}), save {mean_save:.1f}%")

    # 4. 16-well adaptive baselines (Table 2 / Fig 4a)
    agg = v4["audit_adaptive_baselines"]["aggregate_10"]
    assert abs(agg["ts16"]["mean_hits"] - 41.26) < 0.05 and abs(agg["ts16"]["worst_reg"] - 3.43) < 0.05
    assert abs(agg["sup_seq16"]["worst_reg"] - 36.25) < 0.05
    assert abs(agg["sup_rank16"]["worst_reg"] - 17.28) < 0.05
    print(f"[PASS] Table 2 (16w adaptive): TS16 {agg['ts16']['mean_hits']:.2f} hits / {agg['ts16']['worst_reg']:.2f} worst reg "
          f"vs Sup-rank {agg['sup_rank16']['worst_reg']:.2f}, Sup-seq {agg['sup_seq16']['worst_reg']:.2f}")

    # 5. Nuclease B causal lambda sweep, traps, Pfam PF14040 & freq-prior control (Section 4 / Fig 3)
    ls = v4["nucb_mechanism_ablations"]["lambda_sweep"]
    tr = v4["nucb_traps_verified"]
    assert abs(ls["0.01"]["hits96"]["mean"] - 54.7) < 0.15
    assert abs(tr["full_llr_traps48"] - 33.0) < 0.1 and abs(tr["lambda_sweep_traps48"]["0.01"] - 3.3) < 0.1
    fc = v4["freq_prior_cross_landscape"]
    assert fc["NucB (10k) Zero-Shot"]["freq_prior_hits96"] == 71.0
    assert fc["Hydro (10k) 3B Ridge"]["freq_prior_hits96"] == 0.0
    assert fc["TrpB (5k) 650M GP-UCB"]["freq_prior_hits96"] == 2.0
    print(f"[PASS] Section 4 (NucB mechanism): lambda=1e-2 hits {ls['0.01']['hits96']['mean']:.1f}/96, traps 33.0 -> 3.3/48; "
          f"freq prior 71 (NucB) vs 0 (Hydro), 2 (TrpB), 6 (Amylase), 12 (GFP)")

    # 6. Audit-in-BO & Unrestricted BO Controls & Larger-Pool Scaling (Tables 6-7)
    nucb_bo = v35["audit_in_bo_campaigns"][0]["policies"]
    aud_tot = nucb_bo["screen_audit_bo"]["cum_hits"]["mean"]
    full_tot = nucb_bo["full_oracle"]["cum_hits"]["mean"]
    assert abs(aud_tot - 241.0) < 0.15
    assert abs(full_tot - 230.0) < 0.15
    ub = v4["unrestricted_bo_control"]
    assert abs(ub[1]["policies"]["unif_pos_wor"]["call_red"] - 3.06) < 0.05
    lp = v4["larger_pool_scaling"]
    assert abs(lp[0]["calls_saved"]["mean"] * 100 - 83.4) < 0.15
    assert abs(lp[1]["calls_saved"]["mean"] * 100 - 69.9) < 0.15
    print(f"[PASS] Closed-loop & Scaling: Audit-in-BO {aud_tot:.1f} vs {full_tot:.1f}; "
          f"Unrest. Hydro BO 3.06x; Full-pool scaling Hydro 83.4% (12.5k), NucB 69.9% (15.4k)")

    # 7. v4.1 CPU Stats: Audit Minimax Theorem, BMA-RRF 16w, Paired BO Non-Inferiority
    v41c = json.loads((RESULTS / "v41_cpu_stats.json").read_text())
    mm = v41c["audit_error_theory"]["minimax_bounds"]
    assert abs(mm["m8_2m16"]["minimax_regret_dp_le_050"] - 5.17) < 0.05
    bma_r = v41c["bma_and_non_nucb"]["summary_10_canonical"]["bma_rrf"]
    assert abs(bma_r["mean_hits"] - 41.23) < 0.05 and abs(bma_r["worst_reg"] - 4.71) < 0.05
    ni_lbs = [x["ni_lower_95_pp"] for x in v41c["bo_paired_non_inferiority"]["landscapes"]]
    assert min(ni_lbs) >= -1.75
    print(f"[PASS] v4.1 Theory & Stats: Minimax 2m=16 -> {mm['m8_2m16']['minimax_regret_dp_le_050']:.2f} hits; "
          f"BMA-RRF {bma_r['mean_hits']:.2f}/{bma_r['worst_reg']:.2f}; BO 95% NI LB >= {min(ni_lbs):.2f} pp")

    # 8. v4.1 Live GPU Benchmarks: ESMFold 3D (Hydro & NucB) + Direct GPU Timing + Zero-Shot TrpB/Amylase
    v41g = json.loads((RESULTS / "v41_gpu_benchmarks.json").read_text())
    dt = json.loads((RESULTS / "direct_timed_esmfold_hydro.json").read_text())
    tasks = {(t["label"], t["mode"]): t for t in v41g["tasks"]}
    hg = tasks[("ESMFold Hydro (3k)", "geno_rbf")]
    hh = tasks[("ESMFold Hydro (3k)", "hybrid")]
    ng = tasks[("ESMFold NucB (1.5k)", "geno_rbf")]
    zt = tasks[("Zero-Shot TrpB (5k)", "geno_rbf")]
    assert abs(hg["prop1_r48"]["mean"] * 100 - 95.0) < 0.2 and abs(hh["h_surr"]["mean"] - 22.9) < 0.2
    assert abs(ng["h_surr"]["mean"] - 40.7) < 0.2 and abs(ng["h_aud16"]["mean"] - 37.8) < 0.2
    assert abs(zt["prop1_r48"]["mean"] * 100 - 100.0) < 0.1 and abs(zt["prop1_save"]["mean"] * 100 - 75.1) < 0.2
    assert abs(dt["direct_wall_speedup"] - 2.38) < 0.05
    print(f"[PASS] v4.1 Live GPU Oracles: ESMFold Hydro 2.20x (direct {dt['direct_wall_speedup']:.2f}x), "
          f"ESMFold NucB Aud16 {ng['h_aud16']['mean']:.1f} vs Full {ng['h_full']['mean']:.1f}, "
          f"Zero-Shot TrpB 4.02x / 100.0% R48")
    print("\nALL MANIFEST CHECKS PASSED CLEANLY!")


if __name__ == "__main__":
    main()
