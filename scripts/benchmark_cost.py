#!/usr/bin/env python3
"""
benchmark_cost.py - memory and inference cost.

A natural question is whether what the 4,263-dimensional representation costs against a
standard sequence-based architecture. This measures, for CALFP-MHC and for a
matched-capacity one-hot control:

  - parameters, and the size of a saved checkpoint
  - peak memory during a forward pass (CUDA peak VRAM where a GPU is
    present, otherwise peak resident set size)
  - inference throughput in peptides per second, after warm-up
  - training step time

Run it on the GPU you train on; the CPU figures this produces elsewhere are
not what belongs in the paper.

Usage:
    python scripts/benchmark_cost.py --input data_real/el_test.csv \
        [--batch_sizes 32 64 256] [--device cuda] [--repeats 3]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))

import argparse, gc, time, resource
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

from calfp.models.paper_model import PaperCALFP
from calfp.data.train_data_utils import (LabeledPepMHCDataset, load_hla_library,
                                         read_labeled_file)


def peak_mem_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def reset_peak(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def bench(model, loader, device, repeats, label):
    model.to(device).eval()
    reset_peak(device)
    base = peak_mem_mb(device)

    batches = list(loader)
    with torch.no_grad():                       # warm-up, excluded from timing
        model(batches[0][0].to(device), batches[0][1].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    times, n_pairs = [], sum(len(b[0]) for b in batches)
    for _ in range(repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            for pep, mhc, _lab in batches:
                model(pep.to(device), mhc.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    fwd_peak = peak_mem_mb(device)
    pep, mhc, lab = batches[0]
    reset_peak(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = torch.nn.BCEWithLogitsLoss()
    t0 = time.perf_counter()
    for _ in range(3):
        opt.zero_grad()
        crit(model(pep.to(device), mhc.to(device)), lab.float().to(device)).backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_ms = (time.perf_counter() - t0) / 3 * 1000
    train_peak = peak_mem_mb(device)

    best = min(times)
    return {"model": label,
            "params": sum(p.numel() for p in model.parameters()),
            "checkpoint_mb": round(sum(p.numel() * p.element_size()
                                       for p in model.parameters()) / 1024**2, 1),
            "pairs_per_s": round(n_pairs / best, 1),
            "ms_per_pair": round(best / n_pairs * 1000, 3),
            "fwd_peak_mb": round(fwd_peak - base, 1) if device.type == "cuda" else round(fwd_peak, 1),
            "train_peak_mb": round(train_peak, 1),
            "train_step_ms": round(step_ms, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--hla_lib", default="resources/HLA_library.csv")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[32, 64, 256])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="cost_benchmark.csv")
    a = ap.parse_args()

    dev = torch.device(a.device)
    print(f"device: {dev}", end="")
    if dev.type == "cuda":
        print(f"  ({torch.cuda.get_device_name(0)})")
    else:
        print("  -- no GPU here, so peak VRAM is not measured;\n"
              "   rerun on the training GPU for the figure the paper needs")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}\n")

    lib = load_hla_library(a.hla_lib)
    ds = LabeledPepMHCDataset(read_labeled_file(a.input).head(a.n), lib)

    rows = []
    for bs in a.batch_sizes:
        loader = DataLoader(ds, batch_size=bs, shuffle=False)
        for label, kw in (("CALFP-MHC (fingerprint)", {}),
                          ("one-hot control", {"encoding": "onehot"})):
            r = bench(PaperCALFP(**kw), loader, dev, a.repeats, label)
            r["batch_size"] = bs
            rows.append(r)
            print(f"  bs={bs:4d}  {label:26s} {r['pairs_per_s']:>8.1f} pairs/s  "
                  f"{r['ms_per_pair']:>6.3f} ms/pair  peak {r['fwd_peak_mb']:>7.1f} MB  "
                  f"step {r['train_step_ms']:>6.1f} ms")

    # record the device: the figure's title is read from this column, and a
    # throughput table that does not say what it ran on cannot be interpreted
    for r in rows:
        r["device"] = dev.type
    df = pd.DataFrame(rows)[["batch_size", "model", "device", "params",
                             "checkpoint_mb", "pairs_per_s", "ms_per_pair",
                             "fwd_peak_mb", "train_peak_mb", "train_step_ms"]]
    df.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}")
    if dev.type != "cuda":
        print("Peak memory above is process RSS, not VRAM. Label it as such.")


if __name__ == "__main__":
    main()
