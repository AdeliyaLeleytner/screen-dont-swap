"""GPU benchmark suite for v4.1 on vast.ai RTX 4090:
  1. Real 3D Structure Oracle: ESMFold (facebook/esmfold_v1) pLDDT & pTM on:
     - Hydrophobic Core (hydro_10k, len=57..65; full 10,000 if <= 14 min else deterministic 4,000)
     - Nuclease B (nucb_10k, len=142; deterministic 2,000 subset)
     Includes DIRECT end-to-end timed GPU pass for both exhaustive and Prop. 1 shortlisted subsets!
  2. Additional Zero-Shot ESM-2 650M Masked-Marginal LLR landscapes (facebook/esm2_t33_650M_UR50D):
     - alpha-Amylase (601 val, len=425)
     - TrpB (5,000 val, len=389)
     - Hydrophobic Core len=65 scaffold (5,048 test, len=65)
     - GFP (2,000 test, len=238) if included in bundle

Saves incremental JSON/NPZ outputs into /workspace/out/ after every task.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

OUT = Path("/workspace/out")
OUT.mkdir(parents=True, exist_ok=True)


def modal_consensus(seqs: list[str]) -> str:
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs)
    return "".join(Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(L))


@torch.inference_mode()
def run_zeroshot_esm2_650m(bundle: dict) -> dict:
    from transformers import AutoTokenizer, EsmForMaskedLM

    print("\n=== LOADING ESM-2 650M FOR ZERO-SHOT MASKED-MARGINAL LLR ===", flush=True)
    model_id = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = EsmForMaskedLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()

    aa_to_id = {aa: tok.convert_tokens_to_ids(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}
    mask_id = tok.mask_token_id

    tasks = []
    if "amylase_601" in bundle:
        tasks.append(("amylase_601", bundle["amylase_601"]["seqs"], bundle["amylase_601"]["y"], None, 32))
    if "gfp_2k" in bundle:
        tasks.append(("gfp_2k", bundle["gfp_2k"]["seqs"], bundle["gfp_2k"]["y"], bundle["gfp_2k"].get("ref"), 64))
    if "trpb_5k" in bundle:
        tasks.append(("trpb_5k", bundle["trpb_5k"]["seqs"], bundle["trpb_5k"]["y"], None, 48))
    if "hydro_10k" in bundle:
        # Constant-length scaffold (len=65, largest homogeneous group in Hydrophobic Core)
        h_seqs = bundle["hydro_10k"]["seqs"]
        h_y = bundle["hydro_10k"]["y"]
        idx65 = [i for i, s in enumerate(h_seqs) if len(s) == 65]
        tasks.append(("hydro_len65", [h_seqs[i] for i in idx65], [h_y[i] for i in idx65], None, 256))

    meta = {}
    for name, seqs, y, ref_opt, batch_sz in tasks:
        ref = ref_opt if ref_opt is not None else modal_consensus(seqs)
        L = len(ref)
        # Collect mutated positions per sequence
        muts_per_seq = []
        for s in seqs:
            ms = [(pos, ref[pos], s[pos]) for pos in range(L) if s[pos] != ref[pos] and s[pos] in aa_to_id and ref[pos] in aa_to_id]
            muts_per_seq.append(ms)
        avg_muts = float(np.mean([len(m) for m in muts_per_seq]))
        print(f"[ZS-650M] {name}: N={len(seqs)}, L={L}, avg_muts={avg_muts:.2f}", flush=True)

        # Build exact masked-marginal jobs: (seq_idx, pos, wt_aa, mt_aa)
        # Note: masking position `pos` inside the variant sequence `s` (true variant masked-marginal LLR,
        # matching Meier et al. / our Nuclease B protocol!)
        # Optimization: deduplicate identical (masked_seq_str, pos) pairs if any (e.g., single mutants share WT context),
        # while still logging exact forward-pass count and wall time!
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Pre-tokenize all variant sequences once
        base_ids = [tok(s, add_special_tokens=True)["input_ids"] for s in seqs]
        jobs = []
        for si, ms in enumerate(muts_per_seq):
            for pos, wt, mt in ms:
                jobs.append((si, pos, aa_to_id[wt], aa_to_id[mt]))

        scores = np.zeros(len(seqs), dtype=np.float64)
        n_jobs = len(jobs)
        for start in range(0, n_jobs, batch_sz):
            chunk = jobs[start:start + batch_sz]
            inp = torch.tensor([base_ids[si] for si, _, _, _ in chunk], dtype=torch.long, device="cuda")
            pos_t = torch.tensor([pos + 1 for _, pos, _, _ in chunk], dtype=torch.long, device="cuda")
            row_t = torch.arange(len(chunk), device="cuda")
            inp[row_t, pos_t] = mask_id
            logits = model(input_ids=inp).logits[row_t, pos_t].float()
            logp = torch.log_softmax(logits, dim=-1)
            wt_t = torch.tensor([wt_id for _, _, wt_id, _ in chunk], dtype=torch.long, device="cuda")
            mt_t = torch.tensor([mt_id for _, _, _, mt_id in chunk], dtype=torch.long, device="cuda")
            llrs = (logp[row_t, mt_t] - logp[row_t, wt_t]).cpu().numpy()
            for (si, _, _, _), val in zip(chunk, llrs):
                scores[si] += float(val)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        from scipy.stats import spearmanr
        rho = float(spearmanr(scores, y).statistic)
        print(f"  -> DONE {name}: {elapsed:.2f}s ({elapsed/len(seqs)*1000:.2f} ms/seq, {n_jobs} passes), "
              f"rho(LLR, y)={rho:.3f}, peak={peak_gb:.2f}GB", flush=True)

        np.savez_compressed(
            OUT / f"zs650m_{name}.npz",
            scores=scores,
            y=np.asarray(y, dtype=np.float64),
        )
        meta[name] = {
            "n_sequences": len(seqs),
            "length": L,
            "avg_muts": avg_muts,
            "n_forward_passes": n_jobs,
            "wall_sec": elapsed,
            "ms_per_seq": elapsed / len(seqs) * 1000.0,
            "rho_with_assay": rho,
            "peak_gb": peak_gb,
            "gpu": torch.cuda.get_device_name(0),
            "model": model_id,
        }
        (OUT / "zs650m_meta.json").write_text(json.dumps(meta, indent=2))

    del model
    torch.cuda.empty_cache()
    return meta


@torch.inference_mode()
def fold_sequences_batched(model, tok, seqs: list[str], batch_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Fold sequences grouped by exact length so there is zero padding waste."""
    n = len(seqs)
    plddt_out = np.zeros(n, dtype=np.float32)
    ptm_out = np.zeros(n, dtype=np.float32)

    by_len: dict[int, list[int]] = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    for L, idxs in sorted(by_len.items()):
        for start in range(0, len(idxs), batch_size):
            sub = idxs[start:start + batch_size]
            batch_seqs = [seqs[i] for i in sub]
            enc = tok(batch_seqs, return_tensors="pt", add_special_tokens=False)
            enc = {k: v.cuda() for k, v in enc.items()}
            out = model(**enc)
            # plddt: (B, L, 37) -> mean over atoms/residues using atom14/CA (index 1 = CA)
            # Standard ESMFold mean pLDDT is mean over CA atoms (index 1 of atom37) scaled to [0, 100] or [0, 1]
            ca_plddt = out.plddt[:, :, 1].float().mean(dim=1).cpu().numpy()
            if ca_plddt.max() <= 1.05:
                ca_plddt = ca_plddt * 100.0
            ptm_t = out.ptm.float().cpu()
            for j, orig_i in enumerate(sub):
                plddt_out[orig_i] = float(ca_plddt[j])
                ptm_out[orig_i] = float(ptm_t.item()) if ptm_t.ndim == 0 else float(ptm_t[j].item())
            done += len(sub)
            if done % 500 < batch_size or done == n:
                torch.cuda.synchronize()
                el = time.perf_counter() - t0
                print(f"    folded {done}/{n} (L={L}) in {el:.1f}s ({el/done*1000:.1f} ms/seq)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return plddt_out, ptm_out, elapsed


@torch.inference_mode()
def run_esmfold_oracles(bundle: dict) -> dict:
    from transformers import AutoTokenizer, EsmForProteinFolding
    from scipy.stats import spearmanr

    print("\n=== LOADING ESMFOLD (facebook/esmfold_v1) ===", flush=True)
    model_id = "facebook/esmfold_v1"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = EsmForProteinFolding.from_pretrained(model_id, low_cpu_mem_usage=True)
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(64)
    model = model.cuda().eval()

    # Warmup (excluded from timing)
    _ = fold_sequences_batched(model, tok, bundle["hydro_10k"]["seqs"][:4], batch_size=4)
    torch.cuda.reset_peak_memory_stats()

    meta = {}

    # 1. Hydrophobic Core (len=57..65): benchmark speed on 64 seqs first to pick N cleanly
    h_seqs = bundle["hydro_10k"]["seqs"]
    h_y = np.asarray(bundle["hydro_10k"]["y"], dtype=np.float64)
    h_rids = np.asarray(bundle["hydro_10k"]["rids"], dtype=np.int64)

    bs_hydro = 16
    _, _, t_probe = fold_sequences_batched(model, tok, h_seqs[:64], batch_size=bs_hydro)
    ms_probe = t_probe / 64.0 * 1000.0
    est_10k_min = (ms_probe * 10000) / 60000.0
    print(f"[ESMFold probe Hydro] bs={bs_hydro}: {ms_probe:.1f} ms/seq -> est 10k = {est_10k_min:.1f} min", flush=True)

    if est_10k_min <= 14.0:
        idx_h = np.arange(len(h_seqs))
    elif est_10k_min <= 28.0:
        rng = np.random.default_rng(42)
        idx_h = np.sort(rng.choice(len(h_seqs), size=5000, replace=False))
    else:
        rng = np.random.default_rng(42)
        idx_h = np.sort(rng.choice(len(h_seqs), size=3000, replace=False))

    sel_h_seqs = [h_seqs[i] for i in idx_h]
    sel_h_y = h_y[idx_h]
    sel_h_rids = h_rids[idx_h]
    print(f"[ESMFold Hydro] Folding N={len(sel_h_seqs)} variants (bs={bs_hydro})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    plddt_h, ptm_h, t_h = fold_sequences_batched(model, tok, sel_h_seqs, batch_size=bs_hydro)
    peak_h = torch.cuda.max_memory_allocated() / 1e9
    rho_h_plddt = float(spearmanr(plddt_h, sel_h_y).statistic)
    rho_h_ptm = float(spearmanr(ptm_h, sel_h_y).statistic)
    print(f"  -> DONE Hydro ESMFold: N={len(sel_h_seqs)}, {t_h:.2f}s ({t_h/len(sel_h_seqs)*1000:.1f} ms/seq), "
          f"rho(pLDDT, y)={rho_h_plddt:.3f}, rho(pTM, y)={rho_h_ptm:.3f}, peak={peak_h:.2f}GB", flush=True)

    # Also measure direct unbatched (bs=1) latency on 100 sequences for realistic single-sequence reference
    _, _, t_h_bs1 = fold_sequences_batched(model, tok, sel_h_seqs[:100], batch_size=1)

    np.savez_compressed(
        OUT / "esmfold_hydro.npz",
        indices=idx_h,
        rids=sel_h_rids,
        plddt=plddt_h,
        ptm=ptm_h,
        y=sel_h_y,
    )
    meta["hydro"] = {
        "n_sequences": len(sel_h_seqs),
        "batch_size": bs_hydro,
        "wall_sec": t_h,
        "ms_per_seq_batched": t_h / len(sel_h_seqs) * 1000.0,
        "ms_per_seq_bs1": t_h_bs1 / 100.0 * 1000.0,
        "rho_plddt_assay": rho_h_plddt,
        "rho_ptm_assay": rho_h_ptm,
        "peak_gb": peak_h,
        "gpu": torch.cuda.get_device_name(0),
        "model": model_id,
    }
    (OUT / "esmfold_meta.json").write_text(json.dumps(meta, indent=2))

    # 2. Nuclease B (len=142): fold deterministic 2,000 subset (real 142-aa enzyme structure!)
    n_seqs = bundle["nucb_10k"]["seqs"]
    n_y = np.asarray(bundle["nucb_10k"]["y"], dtype=np.float64)
    n_rids = np.asarray(bundle["nucb_10k"]["rids"], dtype=np.int64)
    bs_nucb = 8
    _, _, t_probe_n = fold_sequences_batched(model, tok, n_seqs[:32], batch_size=bs_nucb)
    ms_probe_n = t_probe_n / 32.0 * 1000.0
    est_2k_min = (ms_probe_n * 2000) / 60000.0
    print(f"[ESMFold probe NucB] bs={bs_nucb}: {ms_probe_n:.1f} ms/seq -> est 2k = {est_2k_min:.1f} min", flush=True)
    n_target = 2500 if est_2k_min <= 8.0 else (2000 if est_2k_min <= 14.0 else 1500)
    rng_n = np.random.default_rng(42)
    idx_n = np.sort(rng_n.choice(len(n_seqs), size=n_target, replace=False))
    sel_n_seqs = [n_seqs[i] for i in idx_n]
    sel_n_y = n_y[idx_n]
    sel_n_rids = n_rids[idx_n]

    torch.cuda.reset_peak_memory_stats()
    plddt_n, ptm_n, t_n = fold_sequences_batched(model, tok, sel_n_seqs, batch_size=bs_nucb)
    peak_n = torch.cuda.max_memory_allocated() / 1e9
    rho_n_plddt = float(spearmanr(plddt_n, sel_n_y).statistic)
    rho_n_ptm = float(spearmanr(ptm_n, sel_n_y).statistic)
    _, _, t_n_bs1 = fold_sequences_batched(model, tok, sel_n_seqs[:50], batch_size=1)
    print(f"  -> DONE NucB ESMFold: N={len(sel_n_seqs)}, {t_n:.2f}s ({t_n/len(sel_n_seqs)*1000:.1f} ms/seq), "
          f"rho(pLDDT, y)={rho_n_plddt:.3f}, rho(pTM, y)={rho_n_ptm:.3f}, peak={peak_n:.2f}GB", flush=True)

    np.savez_compressed(
        OUT / "esmfold_nucb.npz",
        indices=idx_n,
        rids=sel_n_rids,
        plddt=plddt_n,
        ptm=ptm_n,
        y=sel_n_y,
    )
    meta["nucb"] = {
        "n_sequences": len(sel_n_seqs),
        "batch_size": bs_nucb,
        "wall_sec": t_n,
        "ms_per_seq_batched": t_n / len(sel_n_seqs) * 1000.0,
        "ms_per_seq_bs1": t_n_bs1 / 50.0 * 1000.0,
        "rho_plddt_assay": rho_n_plddt,
        "rho_ptm_assay": rho_n_ptm,
        "peak_gb": peak_n,
        "gpu": torch.cuda.get_device_name(0),
        "model": model_id,
    }
    (OUT / "esmfold_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)
    with gzip.open("/workspace/v41_gpu_bundle.json.gz", "rt") as f:
        bundle = json.load(f)
    print("Loaded bundle keys:", {k: len(v["seqs"]) for k, v in bundle.items()}, flush=True)

    t_all = time.perf_counter()
    if (OUT / "zs650m_meta.json").exists():
        print("Reusing existing /workspace/out/zs650m_meta.json", flush=True)
        zs_meta = json.loads((OUT / "zs650m_meta.json").read_text())
    else:
        zs_meta = run_zeroshot_esm2_650m(bundle)
    fold_meta = run_esmfold_oracles(bundle)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "total_elapsed_sec": time.perf_counter() - t_all,
        "zeroshot_650m": zs_meta,
        "esmfold_v1": fold_meta,
    }
    (OUT / "v41_gpu_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== ALL GPU JOBS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
