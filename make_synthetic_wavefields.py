import argparse
import csv
import os

import numpy as np
from scipy.io import savemat

from lamb_pinn_inverse import DispersionTable

CASES = [(3, 2.30), (6, 1.00), (12, 1.50), (30, 1.20), (45, 2.00),
         (60, 1.10), (63, 1.50), (63, 2.00), (75, 1.50), (75, 2.00)]


def tone_burst(t, fc, n_cyc):
    T = n_cyc / fc
    s = np.sin(2 * np.pi * fc * t) * 0.5 * (1 - np.cos(2 * np.pi * t / T))
    s[t > T] = 0.0
    return s


def synthesise(E, h, table, rho, t, x, fc=120e3, n_cyc=5, amp=(0.35, 1.0), snr_db=15.0, rng=None):
    dt = t[1] - t[0]
    npad = 8 * t.size
    tp = np.arange(npad) * dt
    S = np.fft.rfft(tone_burst(tp, fc, n_cyc))
    f = np.fft.rfftfreq(npad, dt)
    fz = np.maximum(f, 1.0)
    V = np.zeros((t.size, x.size))
    spread = 1.0 / np.sqrt(np.maximum(x * 1e3, 1.0))
    for a, m in zip(amp, ("S", "A")):
        k = table.k_cpm(fz, E, h, m, rho)
        phase = np.exp(-2j * np.pi * np.outer(k, x))
        V += a * np.fft.irfft(S[:, None] * phase, n=npad, axis=0)[: t.size] * spread[None, :]
    rng = rng or np.random.default_rng(0)
    p_sig = np.mean(V ** 2)
    V += rng.normal(0.0, np.sqrt(p_sig / 10 ** (snr_db / 10)), V.shape)
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="synthetic")
    ap.add_argument("--rho", type=float, default=2810.0)
    ap.add_argument("--nu", type=float, default=0.33)
    ap.add_argument("--snr", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    print("building fine dispersion table (5x the inversion grid) ...")
    table = DispersionTable(a.nu, n_omega=7500)
    t = np.linspace(0, 999e-6, 960)
    x = np.linspace(0, 150e-3, 151)
    rng = np.random.default_rng(a.seed)
    rows = []
    for E, h in CASES:
        name = f"synth_E{E:g}_h{h:.2f}.mat"
        V = synthesise(E * 1e9, h * 1e-3, table, a.rho, t, x, snr_db=a.snr, rng=rng)
        savemat(os.path.join(a.out_dir, name), {"t_us": t * 1e6, "x_mm": x * 1e3, "v": V})
        rows.append((name, E, h))
        print("  wrote", name)
    with open(os.path.join(a.out_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "E_GPa", "h_mm"])
        w.writerows(rows)
    print("manifest:", os.path.join(a.out_dir, "manifest.csv"))


if __name__ == "__main__":
    main()
