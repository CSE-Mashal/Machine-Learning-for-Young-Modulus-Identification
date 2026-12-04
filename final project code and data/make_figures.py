#!/usr/bin/env python3
"""
make_figures.py
===============

Figures of the report that are not produced directly by lamb_pinn_inverse.py
(--plot-dir already writes the f-k figures, Figures 2 and 4).

  Figure 1  prediction errors for the synthetic wavefields
      python make_figures.py errors --results synthetic_results.csv --out fig1_errors.png

  Figure 3  convergence from deliberately offset starting points
      python make_figures.py convergence --file synthetic/synth_E63_h1.50.mat \
             --E-true 63 --h-true 1.50 --out fig3_convergence.png
      (runs three PINN trainings from E+30%/h-20%, E-25%/h+25%, E+20%/h+20%)
"""
import argparse
import csv
import os
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lamb_pinn_inverse as L

OFFSETS = [(+0.30, -0.20), (-0.25, +0.25), (+0.20, +0.20)]


def fig_errors(results, out):
    rows = [r for r in csv.DictReader(open(results)) if r.get("E_err_pct")]
    lab = [f"{float(r['E_true_GPa']):g} GPa\n{float(r['h_true_mm']):.2f} mm" for r in rows]
    eE = [float(r["E_err_pct"]) for r in rows]
    eh = [float(r["h_err_pct"]) for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.bar(x - 0.2, eE, 0.4, label="E error", color="#2a6fb0")
    ax.bar(x + 0.2, eh, 0.4, label="h error", color="#d9822b")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7)
    ax.set_ylabel("Error (%)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_box_aspect(None)
    ax.spines[["top", "right"]].set_visible(True)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print("wrote", out)


def fig_convergence(path, E_true, h_true, out, steps):
    starts = ";".join(f"{E_true*(1+a):.4g},{h_true*(1+b):.4g}" for a, b in OFFSETS)
    with tempfile.TemporaryDirectory() as tmp:
        L.main(["--file", path, "--out", os.path.join(tmp, "r.csv"), "--starts", starts,
                "--history-dir", tmp, "--steps", str(steps)])
        npz = [f for f in os.listdir(tmp) if f.endswith("_history.npz")][0]
        H = dict(np.load(os.path.join(tmp, npz)))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    labels = [f"E {a:+.0%}, h {b:+.0%}" for a, b in OFFSETS]
    for i, lb in enumerate(labels):
        it = np.arange(1, H[f"run{i}_E"].size + 1)
        ax[0].plot(it, 100 * (H[f"run{i}_E"] / 1e9 - E_true) / E_true, label=lb)
        ax[1].plot(it, 100 * (H[f"run{i}_h"] * 1e3 - h_true) / h_true, label=lb)
    ax[2].semilogy(H["run0_L_data"], label=r"$\mathcal{L}_{data}$")
    ax[2].semilogy(H["run0_L_phys"], label=r"$\mathcal{L}_{phys}$")
    for a, t, yl in zip(ax, "abc", ("Error in E (%)", "Error in h (%)", "Loss")):
        a.set_xscale("log"); a.set_xlabel("Iteration"); a.set_ylabel(yl)
        a.set_title(f"({t})", loc="left")
    ax[0].legend(fontsize=7, frameon=False); ax[2].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("errors"); a.add_argument("--results", required=True); a.add_argument("--out", default="fig1_errors.png")
    b = sub.add_parser("convergence")
    b.add_argument("--file", required=True); b.add_argument("--E-true", type=float, required=True)
    b.add_argument("--h-true", type=float, required=True); b.add_argument("--out", default="fig3_convergence.png")
    b.add_argument("--steps", type=int, default=L.DEFAULTS["steps"])
    args = ap.parse_args()
    if args.cmd == "errors":
        fig_errors(args.results, args.out)
    else:
        fig_convergence(args.file, args.E_true, args.h_true, args.out, args.steps)


if __name__ == "__main__":
    main()
