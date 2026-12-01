# Screen, Don't Swap: Tail-Safe Surrogates and Disagreement Audits for Protein Oracles

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24709010.svg)](https://doi.org/10.5281/zenodo.24709010)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official companion repository for **"Screen, Don't Swap: Tail-Safe Surrogates and Disagreement Audits for Protein Oracles"** (v4.1 — RSC *Digital Discovery* / bioRxiv preprint; extended from [ML4Molecules @ NeurIPS 2026](https://openreview.net/forum?id=OybOV6ZeaV)). Permanent archival Concept DOI (all versions): [`10.5281/zenodo.24709010`](https://doi.org/10.5281/zenodo.24709010).

### What's New in `v4.1.0`
- **Live 3D Structure Prediction Benchmarks (`facebook/esmfold_v1`, NVIDIA RTX 4090):** Hydrophobic Core ($N = 3{,}000$, 11.0 min full GPU, direct shortlisted timing **277.6 s vs. 660.3 s = 2.38× real GPU speedup**, 95.0% top-48 recall, Full 43.4 vs. Direct hybrid 22.9 vs. Audit 42.0) and Nuclease B ($N = 1{,}500$, 20.0 min full GPU, 94.6% top-48 recall, Direct 40.7 vs. Full ESMFold 26.3, Audit **37.8**).
- **Multi-Landscape Zero-Shot ESM-2 650M LLR (`scripts/run_gpu_v41.py`):** TrpB ($N = 5{,}000$, **75.1% skip / 4.02× GPU speedup**, **100.0% top-48 recall**, Full 70.1 vs. Direct 51.9 vs. Audit **70.0**) and $\alpha$-Amylase ($N = 601$, 94.4% top-48 recall).
- **Exact Audit Minimax Theory, Bayesian Model Averaging (`BMA-RRF 16w`), and Paired BO Non-Inferiority (`scripts/run_v41_cpu_stats.py`):** proves $2m = 16$ minimizes $\sup_{\Delta p \le 0.50} \mathbb{E}[\text{Regret}_{96}] = 5.17$ hits, adds `BMA-RRF 16w` (41.23 hits / 4.71 worst regret), and establishes 95% paired BO non-inferiority within $\le 1.71$ pp across all five FLIP2 landscapes (within 0.11 pp on Hydro Core at 2.91× fewer calls).

---

## Overview

Evaluating expensive protein language model (PLM) or structure/physics oracles over $10^4$–$10^5$ combinatorial protein variants is costly, yet directly swapping the oracle with a fast distilled surrogate fails in two opposite ways:

1. **Silent upper-tail collapse under nonlocal signal:** On Hydrophobic Core ($N = 10{,}000$), an ESM-2 8M $\to$ 3B affine surrogate reaches Spearman $\rho_S = 0.885$ yet drops top-48 hits from **33.4 to 0.0**.
2. **Surrogate-beats-oracle reversals under evolutionary spikes:** On Nuclease B zero-shot ESM-2 650M LLR, a zero-label genotype RBF surrogate yields **37.4 vs. 14.5** active hits per 96-well plate by shrinking rare Pfam PF14040 consensus reversions (`S114P`, `E69D`, `N129S`).

We unite two lightweight primitives:
- **Zero-leakage without-replacement positive-class conformal screening (Proposition 1):** freezes the Pass-1 upper-tail threshold $\hat{\tau}_1$ to guarantee exact finite-pool conditional coverage ($\ge 1-\alpha$) with zero stratum hyperparameters, skipping **53.3%** of oracle calls on average across 11 settings (scaling to **69.9%–83.4%** on 12.5k–15.4k full pools).
- **16-well disagreement auditing:** spends 16 wells of a 96-well plate testing where the screened oracle and direct surrogate disagree, reducing worst-case regret across 10 regimes from **22.9–27.6 hits down to 4.0 hits** (**3.4 hits** with sequential Thompson sampling) while skipping **51.6%** of oracle calls.

---

## Quickstart (Reproduce All 5 Figures & Audit All Manuscript Numbers in <5 Seconds)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify every headline number in Tables 1-9 and Figures 1-5 against results/*.json
python3 scripts/verify_manifests.py

# 2. Regenerate all 5 publication PDF & PNG figures into figures/
python3 scripts/make_figures.py
```

All precomputed multi-seed manifests (`results/*.json`, `results/trpb_scatter_data.npz`) are included directly in this repository so reviewers and users can audit every table and regenerate all figures without requiring GPU access.

---

## Repository Structure

```text
screen-dont-swap/
├── README.md
├── LICENSE                          # MIT License
├── CITATION.cff                     # Citation metadata (GitHub / Zenodo)
├── requirements.txt                 # Minimal dependencies (numpy, scipy, matplotlib)
├── results/                         # Verified multi-seed JSON/NPZ benchmark manifests
│   ├── v3_master.json               # 11-setting conformal & 6-regime matched-recall Pareto sweeps
│   ├── v3_bo_strict.json            # 5-round closed-loop GP-UCB BO across all 5 FLIP2 landscapes
│   ├── v35_upgrades.json            # Exact without-replacement Prop. 1, 10-regime audits, Audit-in-BO
│   ├── v4_rsc_suite.json            # Causal lambda sweep, freq-prior controls, 16w adaptive baselines,
│   │                                # fixed-percentile FP40/FP20, unrestricted BO, larger-pool scaling
│   ├── nucb_pfam_structure.json     # PDB 5OMT crystal geometry + 264 UniProtKB Pfam PF14040 homologs
│   ├── nucb_llr_mechanism_10seed.json # Fixed mutation-count strata & top-48 enrichment (Nuclease B)
│   ├── wall_clock_manifests.json    # Logged NVIDIA H200 / RTX 4090 encoding & zero-shot LLR timings
│   └── trpb_scatter_data.npz        # Held-out TrpB GP-UCB scatter coordinates for Figure 2a
└── scripts/
    ├── verify_manifests.py          # Automated verification of all manuscript claims vs results/
    ├── make_figures.py              # Generates Figures 1-5 (PDF + PNG) with automated typography audit
    ├── orx_figstyle.py              # Colorblind-safe Okabe-Ito publication styling & layout checker
    ├── run_v3_benchmarks.py         # Static conformal (weighted & marginal), Pareto, & shift controls
    ├── run_v3_uniform_default.py    # Uniform positive-class screening benchmarks
    ├── run_v3_bo_strict.py          # 5-round closed-loop Matérn-5/2 GP-UCB BO across 5 FLIP2 datasets
    ├── run_v35_upgrades.py          # Exact without-replacement Prop. 1, 96-well audits, Audit-in-BO
    ├── run_v4_rsc_suite.py          # Causal lambda sweep, 16w adaptive baselines, FP40, unrest. BO, scaling
    ├── killtest_phase1.py           # Shared data loaders, binary mutation matrix & hybrid kernel routines
    ├── benchmark_bo_5round.py       # Matérn-5/2 GP-UCB marginal-likelihood fitting utilities
    └── benchmark_mondrian.py        # Marginal residual conformal screening baseline
```

---

## Mapping Manuscript Figures & Tables to Scripts and Manifests

| Manuscript Item | Description | Script | Result Manifest |
|---|---|---|---|
| **Figure 1** | Screen-then-audit protocol & 10-regime 96-well yield | `scripts/make_figures.py` | `results/v35_upgrades.json` |
| **Figure 2** | Tail compression, $\alpha=0.10$ calibration (`FP40` & marginal), Pareto | `scripts/make_figures.py` | `results/v3_master.json`, `v35_upgrades.json`, `v4_rsc_suite.json`, `trpb_scatter_data.npz` |
| **Figure 3** | Fixed-$m$ strata, Pfam `PF14040` traps, causal $\lambda$-sweep, freq-prior failure | `scripts/make_figures.py` | `results/nucb_llr_mechanism_10seed.json`, `v4_rsc_suite.json`, `nucb_pfam_structure.json` |
| **Figure 4** | 0w & 16w adaptive baselines, audit budget sweep, Audit-in-BO switch | `scripts/make_figures.py` | `results/v35_upgrades.json`, `v4_rsc_suite.json` |
| **Figure 5** | 5-landscape closed-loop BO & positional shift boundary | `scripts/make_figures.py` | `results/v3_bo_strict.json` |
| **Table 1** | 10-regime 96-well plate results + GFP `[hyb]` transparency row | `scripts/run_v35_upgrades.py`, `run_v4_rsc_suite.py` | `results/v35_upgrades.json`, `v4_rsc_suite.json` |
| **Table 2** | 0-label & 16-label adaptive baselines (Disagreement, TS, Rand, Sup-rank, Sup-seq) | `scripts/run_v4_rsc_suite.py` | `results/v4_rsc_suite.json` |
| **Table 3** | Measured GPU/CPU wall-clock accounting & cost-regime break-even guide | `scripts/run_v35_upgrades.py` | `results/wall_clock_manifests.json`, `v35_upgrades.json` |
| **Table 4** | 11-setting conformal comparison (Marginal, `FP40`, Prop. 1 Uniform, Prop. 2 Weighted) | `scripts/run_v35_upgrades.py`, `run_v4_rsc_suite.py` | `results/v35_upgrades.json`, `v3_master.json`, `v4_rsc_suite.json` |
| **Table 5** | 6-regime matched-recall Pareto sweeps ($\alpha \in [0.01, 0.40]$) | `scripts/run_v3_benchmarks.py` | `results/v3_master.json` |
| **Table 6** | Unified closed-loop Audit-in-BO campaigns (NucB Cold-Start, Hydro, TrpB) | `scripts/run_v35_upgrades.py` | `results/v35_upgrades.json` |
| **Table 7** | 5-landscape closed-loop BO + unrestricted random-initialization controls | `scripts/run_v3_bo_strict.py`, `run_v4_rsc_suite.py` | `results/v3_bo_strict.json`, `v4_rsc_suite.json` |
| **Table 8** | Nuclease B fixed mutation-count stratification ($m = 2 \dots 12$) | `scripts/killtest_phase1.py` | `results/nucb_llr_mechanism_10seed.json` |
| **Table 9** | Exchangeability boundary under FLIP2 split shifts & GFP positional crossover | `scripts/run_v3_benchmarks.py` | `results/v3_master.json` |

---

## Re-running Benchmarks from Raw Datasets

All underlying datasets and pretrained weights are public:
1. **FLIP2 benchmarks** (Nuclease B, Hydrophobic Core, TrpB, $\alpha$-Amylase, IRED): Didi et al. (2026), FLIP2 benchmark suite.
2. **avGFP multi-mutants**: Sarkisyan et al. (2016), *Nature* 533, 397–401.
3. **Pretrained PLMs**: ESM-2 (`esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, `esm2_t36_3B_UR50D`) and ESM-1v (`esm1v_t33_650M_UR90S_1`).
4. **Structural & evolutionary verification**: Crystal structure **PDB 5OMT** (Baslé et al., 2018) and UniProtKB **Pfam PF14040** (Mistry et al., 2021).

All static benchmark seeds are fixed to `101..110`; all closed-loop BO, unrestricted BO, and Audit-in-BO seeds are fixed to `1..10`; oracle training split seeds are fixed to `42`.

---

## License

Released under the [MIT License](LICENSE).
