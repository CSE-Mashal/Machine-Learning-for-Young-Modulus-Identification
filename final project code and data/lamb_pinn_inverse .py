from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.io import loadmat
from scipy.optimize import brentq, least_squares
from scipy.signal import butter, sosfiltfilt

DEFAULTS = dict(
    rho=2810.0,
    nu=0.33,
    f_lo=60e3, f_hi=180e3,
    E_bounds=(1e9, 300e9),
    h_bounds=(0.2e-3, 10e-3),
    hidden=32,
    n_colloc=200,
    lam0=0.1, lam1=10.0, lam_ramp=2000,
    pre_steps=1500, pre_lr=5e-3,
    steps=4000, lr_net=2e-3, lr_theta=5e-3, lr_floor=0.05,
    reassign_every=200, outlier=0.15,
    n_starts=3, grid_E=40, grid_h=30,
    min_pts=5, min_share=0.20,
    x_skip_mm=5.0, mute_factor=4.0, mute_tail_frac=0.30, mute_pad_us=40.0,
    nfft=4096, peak_global=0.08, peak_local=0.25, max_peaks=4, min_sep_cpm=30.0,
)


def _trig(x2):
    x2 = np.asarray(x2, dtype=float)
    pos = x2 >= 0
    s = np.sqrt(np.abs(x2))
    a = np.minimum(s, 700.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(pos, np.cos(s), np.cosh(a))
        sc_pos = np.where(s > 1e-8, np.sin(s) / np.where(s > 1e-8, s, 1.0), 1.0 - x2 / 6.0)
        sc_neg = np.where(a > 1e-8, np.sinh(a) / np.where(a > 1e-8, a, 1.0), 1.0 - x2 / 6.0)
        sc = np.where(pos, sc_pos, sc_neg)
        xs = np.where(pos, s * np.sin(s), -a * np.sinh(a))
    return c, sc, xs


def D_sym(Xi, Om, kappa2):
    P2 = Om ** 2 / kappa2 - Xi ** 2
    Q2 = Om ** 2 - Xi ** 2
    cP, scP, xsP = _trig(P2)
    cQ, scQ, xsQ = _trig(Q2)
    return (Xi ** 2 - Q2) ** 2 * cP * scQ + 4.0 * Xi ** 2 * xsP * cQ


def D_anti(Xi, Om, kappa2):
    P2 = Om ** 2 / kappa2 - Xi ** 2
    Q2 = Om ** 2 - Xi ** 2
    cP, scP, xsP = _trig(P2)
    cQ, scQ, xsQ = _trig(Q2)
    return (Xi ** 2 - Q2) ** 2 * scP * cQ + 4.0 * Xi ** 2 * cP * xsQ


D_FUN = {"S": D_sym, "A": D_anti}


def kappa2_of(nu):
    return 2.0 * (1.0 - nu) / (1.0 - 2.0 * nu)


def c_T(E, rho, nu):
    return np.sqrt(E / (2.0 * rho * (1.0 + nu)))


class DispersionTable:

    def __init__(self, nu, n_omega=1500, om_min=1e-3, om_max=25.0, n_scan=2500):
        self.nu = nu
        self.kappa2 = kappa2_of(nu)
        self.Om = np.geomspace(om_min, om_max, n_omega)
        self.Xi = {m: self._solve(m, n_scan) for m in ("S", "A")}
        self._lOm = np.log(self.Om)
        self._lXi = {m: np.log(self.Xi[m]) for m in ("S", "A")}

    def _solve(self, mode, n_scan):
        D = D_FUN[mode]
        out = np.empty_like(self.Om)
        for i, om in enumerate(self.Om):
            xi_max = 2.0 * max(om, np.sqrt(om)) + 0.1
            xi = np.linspace(xi_max * 1e-4, xi_max, n_scan)
            d = D(xi, om, self.kappa2)
            sc = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
            if sc.size == 0:
                raise RuntimeError(f"no {mode}0 root at Omega={om:.4g}")
            j = sc[-1]
            out[i] = brentq(lambda z: D(z, om, self.kappa2), xi[j], xi[j + 1], xtol=1e-13)
        return out

    def Xi_of(self, Om, mode):
        Om = np.clip(Om, self.Om[0], self.Om[-1])
        return np.exp(np.interp(np.log(Om), self._lOm, self._lXi[mode]))

    def k_cpm(self, f, E, h, mode, rho):
        d = 0.5 * h
        Om = 2.0 * np.pi * f * d / c_T(E, rho, self.nu)
        return self.Xi_of(Om, mode) / (2.0 * np.pi * d)


def load_wavefield(path, tkey=None, xkey=None, vkey=None):
    try:
        m = loadmat(path, squeeze_me=True)
    except NotImplementedError:
        import h5py
        with h5py.File(path, "r") as fh:
            m = {k: np.array(fh[k]).T for k in fh.keys()}
    m = {k: np.asarray(v) for k, v in m.items() if not k.startswith("__")}
    num = {k: v for k, v in m.items() if np.issubdtype(v.dtype, np.number)}

    if vkey is None:
        twod = [k for k, v in num.items() if v.ndim == 2 and min(v.shape) > 1]
        if not twod:
            raise ValueError(f"{path}: no 2-D wavefield found; use --vkey")
        vkey = max(twod, key=lambda k: num[k].size)
    V = np.asarray(num[vkey], dtype=float)
    vecs = {k: np.ravel(v).astype(float) for k, v in num.items() if v.ndim == 1 or min(v.shape) == 1}

    def pick(key, n, hints):
        if key is not None:
            return np.ravel(num[key]).astype(float)
        cands = [k for k, v in vecs.items() if v.size == n]
        for h in hints:
            for k in cands:
                if h in k.lower():
                    return vecs[k]
        return vecs[cands[0]] if cands else None

    t = pick(tkey, V.shape[0], ("time", "t"))
    x = pick(xkey, V.shape[1], ("pos", "x", "dist"))
    if t is None or x is None:
        V = V.T
        t = pick(tkey, V.shape[0], ("time", "t"))
        x = pick(xkey, V.shape[1], ("pos", "x", "dist"))
    if t is None or x is None:
        raise ValueError(f"{path}: cannot match time/position vectors; use --tkey/--xkey")
    return t * 1e-6, x * 1e-3, V


@dataclass
class Ridges:
    f: np.ndarray
    k: np.ndarray
    w: np.ndarray
    spec_f: np.ndarray = field(default=None, repr=False)
    spec_k: np.ndarray = field(default=None, repr=False)
    spec: np.ndarray = field(default=None, repr=False)


def extract_ridges(t, x, V, cfg=DEFAULTS):
    dt = float(np.median(np.diff(t)))
    dx = float(np.median(np.diff(x)))
    fs = 1.0 / dt

    keep = x >= x[0] + cfg["x_skip_mm"] * 1e-3
    x, V = x[keep], V[:, keep]

    sos = butter(4, [cfg["f_lo"], cfg["f_hi"]], btype="band", fs=fs, output="sos")
    V = sosfiltfilt(sos, V, axis=0)

    nt = V.shape[0]
    floor = np.sqrt(np.mean(V[int((1 - cfg["mute_tail_frac"]) * nt):] ** 2))
    above = np.where(np.any(np.abs(V) > cfg["mute_factor"] * floor, axis=1))[0]
    if above.size:
        t_end = t[above[-1]] + cfg["mute_pad_us"] * 1e-6
        n_end = min(nt, int(np.searchsorted(t, t_end)))
        n_tap = max(4, int(20e-6 / dt))
        win = np.ones(nt)
        a = max(0, n_end - n_tap)
        win[a:n_end] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, n_end - a)))
        win[n_end:] = 0.0
        V = V * win[:, None]

    V = V * np.hanning(V.shape[1])[None, :]
    nfft = cfg["nfft"]
    F = np.fft.rfft(V, n=nfft, axis=0)
    F = np.fft.fft(F, n=nfft, axis=1)
    f = np.fft.rfftfreq(nfft, dt)
    kx = np.fft.fftfreq(nfft, dx)
    band = (f >= cfg["f_lo"]) & (f <= cfg["f_hi"])
    F = np.abs(F[band])
    f = f[band]
    pos, neg = kx > 0, kx < 0
    if np.sum(F[:, neg] ** 2) > np.sum(F[:, pos] ** 2):
        A, k = F[:, neg][:, ::-1], -kx[neg][::-1]
    else:
        A, k = F[:, pos], kx[pos]
    order = np.argsort(k)
    A, k = A[:, order], k[order]
    gmax = A.max()
    dk = k[1] - k[0]
    sep = max(1, int(round(cfg["min_sep_cpm"] / dk)))

    ff, kk, ww = [], [], []
    for i in range(A.shape[0]):
        a = A[i]
        thr = max(cfg["peak_global"] * gmax, cfg["peak_local"] * a.max())
        loc = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > thr))[0] + 1
        loc = loc[np.argsort(a[loc])[::-1]]
        chosen = []
        for j in loc:
            if all(abs(j - c) >= sep for c in chosen):
                chosen.append(j)
            if len(chosen) == cfg["max_peaks"]:
                break
        for j in chosen:
            y0, y1, y2 = np.log(a[j - 1] + 1e-300), np.log(a[j]), np.log(a[j + 1] + 1e-300)
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            ff.append(f[i]); kk.append(k[j] + np.clip(off, -0.5, 0.5) * dk); ww.append(a[j] / gmax)

    kmax_plot = min(k[-1], 1.6 * max(kk)) if kk else k[-1]
    sel = k <= kmax_plot
    return Ridges(np.array(ff), np.array(kk), np.array(ww), f, k[sel], A[:, sel] / gmax)


class MLP:

    def __init__(self, hidden, rng):
        def glorot(n_out, n_in):
            return rng.normal(0.0, np.sqrt(2.0 / (n_in + n_out)), (n_out, n_in))
        self.p = [glorot(hidden, 1), np.zeros(hidden),
                  glorot(hidden, hidden), np.zeros(hidden),
                  glorot(1, hidden) * 0.1, np.zeros(1)]
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.t = 0

    @property
    def n_params(self):
        return sum(q.size for q in self.p)

    def forward(self, x):
        W1, b1, W2, b2, W3, b3 = self.p
        a1 = np.tanh(np.outer(x, W1[:, 0]) + b1)
        a2 = np.tanh(a1 @ W2.T + b2)
        out = a2 @ W3[0] + b3[0]
        return out, (x, a1, a2)

    def backward(self, cache, g):
        x, a1, a2 = cache
        W1, b1, W2, b2, W3, b3 = self.p
        gW3 = (g @ a2)[None, :]
        gb3 = np.array([g.sum()])
        d2 = np.outer(g, W3[0]) * (1.0 - a2 ** 2)
        gW2 = d2.T @ a1
        gb2 = d2.sum(0)
        d1 = (d2 @ W2) * (1.0 - a1 ** 2)
        gW1 = (d1.T @ x)[:, None]
        gb1 = d1.sum(0)
        return [gW1, gb1, gW2, gb2, gW3, gb3]

    def adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / (1 - b1 ** self.t)
            vh = self.v[i] / (1 - b2 ** self.t)
            self.p[i] -= lr * mh / (np.sqrt(vh) + eps)

    def reset_adam(self):
        self.m = [np.zeros_like(q) for q in self.p]
        self.v = [np.zeros_like(q) for q in self.p]
        self.t = 0


class Adam2:

    def __init__(self):
        self.m = np.zeros(2); self.v = np.zeros(2); self.t = 0

    def step(self, theta, g, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        self.m = b1 * self.m + (1 - b1) * g
        self.v = b2 * self.v + (1 - b2) * g * g
        mh = self.m / (1 - b1 ** self.t)
        vh = self.v / (1 - b2 ** self.t)
        return theta - lr * mh / (np.sqrt(vh) + eps)


def physics_residual(mode, Xi, Om, kappa2, rel=1e-6):
    D = D_FUN[mode]
    d0 = D(Xi, Om, kappa2)
    hx, ho = rel * Xi, rel * Om
    dDx = (D(Xi + hx, Om, kappa2) - D(Xi - hx, Om, kappa2)) / (2 * hx)
    dDo = (D(Xi, Om + ho, kappa2) - D(Xi, Om - ho, kappa2)) / (2 * ho)
    den = Xi * dDx
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    R = d0 / den
    s = Om * dDo / den
    return R, s


def assign_modes(f, k, kS, kA, outlier):
    rS = np.abs(k - kS) / kS
    rA = np.abs(k - kA) / kA
    lab = np.where(rS <= rA, 0, 1)
    lab[np.minimum(rS, rA) > outlier] = -1
    return lab


def grid_starts(ridges, table, rho, cfg):
    Es = np.geomspace(*cfg["E_bounds"], cfg["grid_E"])
    hs = np.geomspace(*cfg["h_bounds"], cfg["grid_h"])
    f, k, w = ridges.f, ridges.k, ridges.w
    cost = np.empty((Es.size, hs.size))
    cap = cfg["outlier"] ** 2
    for i, E in enumerate(Es):
        for j, h in enumerate(hs):
            kS = table.k_cpm(f, E, h, "S", rho)
            kA = table.k_cpm(f, E, h, "A", rho)
            r2 = np.minimum(((k - kS) / kS) ** 2, ((k - kA) / kA) ** 2)
            cost[i, j] = np.sum(w * np.minimum(r2, cap)) / np.sum(w)
    order = np.argsort(cost, axis=None)
    starts = []
    for idx in order:
        i, j = np.unravel_index(idx, cost.shape)
        if all(abs(i - a) >= 3 or abs(j - b) >= 3 for a, b in starts):
            starts.append((i, j))
        if len(starts) == cfg["n_starts"]:
            break
    return [(Es[i], hs[j]) for i, j in starts]


@dataclass
class RunResult:
    E: float
    h: float
    L_data: float
    L_phys: float
    nS: int
    nA: int
    shareS: float
    shareA: float
    phi: float
    two_mode: bool
    start: tuple
    nets: dict
    k0: dict
    history: dict


def train_one(ridges, table, rho, E0, h0, cfg, rng, keep_history=False):
    kappa2 = table.kappa2
    nu = table.nu
    f_lo, f_hi = cfg["f_lo"], cfg["f_hi"]
    fhat = lambda f: 2.0 * (f - f_lo) / (f_hi - f_lo) - 1.0
    fc = np.linspace(f_lo, f_hi, cfg["n_colloc"])
    fc_hat = fhat(fc)
    f_r, k_r, w_r = ridges.f, ridges.k, ridges.w
    fr_hat = fhat(f_r)
    W_all = np.sum(w_r)
    modes = ("S", "A")

    f_mid = 0.5 * (f_lo + f_hi)
    k0 = {m: float(table.k_cpm(f_mid, E0, h0, m, rho)) for m in modes}
    nets = {m: MLP(cfg["hidden"], rng) for m in modes}

    for m in modes:
        target = np.log(table.k_cpm(fc, E0, h0, m, rho) / k0[m])
        net = nets[m]
        for it in range(cfg["pre_steps"]):
            out, cache = net.forward(fc_hat)
            g = 2.0 * (out - target) / fc.size
            lr = cfg["pre_lr"] * (cfg["lr_floor"] + (1 - cfg["lr_floor"]) * 0.5 * (1 + np.cos(np.pi * it / cfg["pre_steps"])))
            net.adam(net.backward(cache, g), lr)
        net.reset_adam()

    theta = np.array([np.log(E0), np.log(h0)])
    lo = np.log([cfg["E_bounds"][0], cfg["h_bounds"][0]])
    hi = np.log([cfg["E_bounds"][1], cfg["h_bounds"][1]])
    opt_theta = Adam2()
    hist = {"E": [], "h": [], "L_data": [], "L_phys": []} if keep_history else None
    labels = None
    steps = cfg["steps"]

    for it in range(steps):
        E, h = np.exp(theta)
        d = 0.5 * h
        cT = c_T(E, rho, nu)
        lam = cfg["lam0"] + (cfg["lam1"] - cfg["lam0"]) * min(it / cfg["lam_ramp"], 1.0)
        decay = cfg["lr_floor"] + (1 - cfg["lr_floor"]) * 0.5 * (1 + np.cos(np.pi * it / steps))

        x_all = np.concatenate([fr_hat, fc_hat])
        outs, caches, kr = {}, {}, {}
        for m in modes:
            outs[m], caches[m] = nets[m].forward(x_all)
            kr[m] = k0[m] * np.exp(outs[m][: f_r.size])

        if labels is None or it % cfg["reassign_every"] == 0:
            labels = assign_modes(f_r, k_r, kr["S"], kr["A"], cfg["outlier"])

        g_theta = np.zeros(2)
        L_data = 0.0
        L_phys = 0.0
        grads_out = {}
        for mi, m in enumerate(modes):
            g_out = np.zeros(x_all.size)
            sel = labels == mi
            r = (k_r[sel] - kr[m][sel]) / kr[m][sel]
            L_data += np.sum(w_r[sel] * r ** 2) / W_all
            g_out[: f_r.size][sel] = 2.0 * w_r[sel] * r * (-k_r[sel] / kr[m][sel]) / W_all
            kc = k0[m] * np.exp(outs[m][f_r.size:])
            Xi = 2.0 * np.pi * kc * d
            Om = 2.0 * np.pi * fc * d / cT
            R, s = physics_residual(m, Xi, Om, kappa2)
            R = np.clip(R, -0.5, 0.5)
            L_phys += np.sum(R ** 2) / fc.size
            gR = lam * 2.0 * R / fc.size
            g_out[f_r.size:] = gR
            g_theta[0] += np.sum(gR * (-0.5 * s))
            g_theta[1] += np.sum(gR * (1.0 + s))
            grads_out[m] = g_out

        for m in modes:
            nets[m].adam(nets[m].backward(caches[m], grads_out[m]), cfg["lr_net"] * decay)
        theta = np.clip(opt_theta.step(theta, g_theta, cfg["lr_theta"] * decay), lo, hi)

        if keep_history:
            hist["E"].append(float(np.exp(theta[0]))); hist["h"].append(float(np.exp(theta[1])))
            hist["L_data"].append(float(L_data)); hist["L_phys"].append(float(L_phys))

    E, h = np.exp(theta)
    d = 0.5 * h
    cT = c_T(E, rho, nu)
    kr = {m: k0[m] * np.exp(nets[m].forward(fr_hat)[0]) for m in modes}
    labels = assign_modes(f_r, k_r, kr["S"], kr["A"], cfg["outlier"])
    L_data, L_phys = 0.0, 0.0
    for mi, m in enumerate(modes):
        sel = labels == mi
        r = (k_r[sel] - kr[m][sel]) / kr[m][sel]
        L_data += np.sum(w_r[sel] * r ** 2)
        kc = k0[m] * np.exp(nets[m].forward(fc_hat)[0])
        R, _ = physics_residual(m, 2 * np.pi * kc * d, 2 * np.pi * fc * d / cT, kappa2)
        L_phys += np.sum(R ** 2) / fc.size
    W_in = np.sum(w_r[labels >= 0])
    L_data = L_data / W_in if W_in > 0 else np.inf
    nS, nA = int(np.sum(labels == 0)), int(np.sum(labels == 1))
    shareS = float(np.sum(w_r[labels == 0]) / W_in) if W_in > 0 else 0.0
    shareA = float(np.sum(w_r[labels == 1]) / W_in) if W_in > 0 else 0.0
    two = (nS >= cfg["min_pts"] and nA >= cfg["min_pts"]
           and shareS >= cfg["min_share"] and shareA >= cfg["min_share"])
    return RunResult(float(E), float(h), float(L_data), float(L_phys), nS, nA, shareS, shareA,
                     float(W_in / W_all), bool(two), (E0, h0), nets, k0, hist)


def select_run(runs):
    two = [r for r in runs if r.two_mode]
    if two:
        return min(two, key=lambda r: (r.L_data + r.L_phys) / max(r.phi, 1e-9))
    return max(runs, key=lambda r: r.shareS)


def flags_for(r, cfg):
    fl = []
    if not r.two_mode:
        fl.append("one mode only: h not identifiable; E valid only if visible mode is S0")
    for val, (lo, hi), name in ((r.E, cfg["E_bounds"], "E"), (r.h, cfg["h_bounds"], "h")):
        if val <= lo * 1.02 or val >= hi / 1.02:
            fl.append(f"{name} at search-range limit")
    if np.sqrt(r.L_data) > 0.05:
        fl.append("data residual > 5%")
    if np.sqrt(r.L_phys / 2.0) > 0.01:
        fl.append("physics residual > 1%")
    return fl


def ls_fit(ridges, table, rho, E0, h0, cfg, n_iter=4):
    f, k, w = ridges.f, ridges.k, ridges.w
    lo = np.log([cfg["E_bounds"][0], cfg["h_bounds"][0]])
    hi = np.log([cfg["E_bounds"][1], cfg["h_bounds"][1]])
    th = np.array([np.log(E0), np.log(h0)])
    for _ in range(n_iter):
        E, h = np.exp(th)
        lab = assign_modes(f, k, table.k_cpm(f, E, h, "S", rho), table.k_cpm(f, E, h, "A", rho), cfg["outlier"])
        if np.sum(lab >= 0) < 2:
            break

        def res(t):
            Ee, hh = np.exp(t)
            out = np.zeros(f.size)
            for mi, m in enumerate("SA"):
                sel = lab == mi
                km = table.k_cpm(f[sel], Ee, hh, m, rho)
                out[sel] = np.sqrt(w[sel]) * (k[sel] - km) / km
            return out

        th = least_squares(res, th, bounds=(lo, hi), x_scale=0.1).x
    return tuple(np.exp(th))


def invert_file(path, table, rho, cfg, args, E_true=None, h_true=None):
    t, x, V = load_wavefield(path, args.tkey, args.xkey, args.vkey)
    ridges = extract_ridges(t, x, V, cfg)
    if ridges.f.size < 10:
        raise RuntimeError("fewer than 10 ridge points extracted")
    rng = np.random.default_rng(args.seed)
    starts = parse_starts(args.starts) if args.starts else grid_starts(ridges, table, rho, cfg)
    t0 = time.time()
    runs = [train_one(ridges, table, rho, E0, h0, cfg, rng, keep_history=bool(args.history_dir))
            for E0, h0 in starts]
    best = select_run(runs)
    fl = flags_for(best, cfg)
    row = dict(
        file=os.path.basename(path),
        E_pred_GPa=best.E / 1e9, h_pred_mm=best.h * 1e3,
        rms_data_pct=100 * np.sqrt(best.L_data), rms_phys_pct=100 * np.sqrt(best.L_phys / 2.0),
        n_S0=best.nS, n_A0=best.nA, share_S0=best.shareS, share_A0=best.shareA,
        two_mode=best.two_mode,
        start_E_GPa=best.start[0] / 1e9, start_h_mm=best.start[1] * 1e3,
        flags="; ".join(fl) if fl else "none",
        runtime_s=time.time() - t0,
    )
    if args.ls:
        gE, gh = grid_starts(ridges, table, rho, cfg)[0] if not args.starts else starts[0]
        lsE, lsh = ls_fit(ridges, table, rho, gE, gh, cfg)
        row.update(ls_E_GPa=lsE / 1e9, ls_h_mm=lsh * 1e3)
    if E_true is not None:
        row.update(E_true_GPa=E_true, E_err_pct=100 * (row["E_pred_GPa"] - E_true) / E_true)
        if args.ls:
            row["ls_E_err_pct"] = 100 * (row["ls_E_GPa"] - E_true) / E_true
    if h_true is not None:
        row.update(h_true_mm=h_true, h_err_pct=100 * (row["h_pred_mm"] - h_true) / h_true)
        if args.ls:
            row["ls_h_err_pct"] = 100 * (row["ls_h_mm"] - h_true) / h_true
    if args.plot_dir:
        plot_fk(ridges, best, table, rho, cfg, os.path.join(args.plot_dir, os.path.splitext(row["file"])[0] + "_fk.png"))
    if args.history_dir:
        os.makedirs(args.history_dir, exist_ok=True)
        np.savez(os.path.join(args.history_dir, os.path.splitext(row["file"])[0] + "_history.npz"),
                 **{f"run{i}_{k}": np.array(v) for i, r in enumerate(runs) for k, v in r.history.items()},
                 starts=np.array(starts))
    return row


def plot_fk(ridges, run, table, rho, cfg, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    f_lo, f_hi = cfg["f_lo"], cfg["f_hi"]
    ff = np.linspace(f_lo, f_hi, 300)
    fh = 2 * (ff - f_lo) / (f_hi - f_lo) - 1
    fig, ax = plt.subplots(figsize=(6, 4.3))
    ax.imshow(ridges.spec.T, origin="lower", aspect="auto", cmap="viridis",
              extent=[ridges.spec_f[0] / 1e3, ridges.spec_f[-1] / 1e3, ridges.spec_k[0], ridges.spec_k[-1]])
    ax.plot(ridges.f / 1e3, ridges.k, "o", mfc="white", mec="0.3", mew=0.3, ms=2.5, ls="none", label="ridge points")
    for m, col, nm in (("S", "red", "S0"), ("A", "magenta", "A0")):
        kn = run.k0[m] * np.exp(run.nets[m].forward(fh)[0])
        ax.plot(ff / 1e3, kn, "-", color=col, lw=2, label=f"PINN {nm}")
        ax.plot(ff / 1e3, table.k_cpm(ff, run.E, run.h, m, rho), "--", color="k", lw=1.2,
                label="Rayleigh-Lamb at estimate" if m == "S" else None)
    ax.set_xlim(f_lo / 1e3, f_hi / 1e3)
    ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("Wavenumber (cycles/m)")
    ax.set_title(f"E = {run.E/1e9:.2f} GPa, h = {run.h*1e3:.3f} mm")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)


def parse_starts(s):
    out = []
    for part in s.split(";"):
        E, h = (float(v) for v in part.split(","))
        out.append((E * 1e9, h * 1e-3))
    return out


def read_manifest(path, data_dir):
    rows = []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            fn = r.get("file") or r.get("waveform_file") or r.get("filename") or r.get("path")
            E = r.get("e_gpa") or r.get("e") or ""
            h = r.get("h_mm") or r.get("thickness_mm") or r.get("h") or ""
            rows.append((os.path.join(data_dir, fn) if data_dir else fn,
                         float(E) if E else None, float(h) if h else None))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", help="CSV with columns file,E_GPa,h_mm (labels optional)")
    g.add_argument("--file", help="single MAT file")
    ap.add_argument("--data-dir", default="", help="folder holding the MAT files of the manifest")
    ap.add_argument("--out", default="pinn_results.csv")
    ap.add_argument("--calib", help="JSON with calibrated rho and nu")
    ap.add_argument("--rho", type=float, default=DEFAULTS["rho"])
    ap.add_argument("--nu", type=float, default=DEFAULTS["nu"])
    ap.add_argument("--ls", action="store_true", help="also run the least-squares dispersion fit")
    ap.add_argument("--starts", help="override grid starts, e.g. '82,1.2;47,1.9' (GPa,mm)")
    ap.add_argument("--plot-dir", help="save f-k figures here")
    ap.add_argument("--history-dir", help="save training histories (npz) here")
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tkey"); ap.add_argument("--xkey"); ap.add_argument("--vkey")
    args = ap.parse_args(argv)

    cfg = dict(DEFAULTS); cfg["steps"] = args.steps; cfg["lam_ramp"] = args.steps // 2
    rho, nu = args.rho, args.nu
    if args.calib:
        with open(args.calib) as fh:
            c = json.load(fh)
        rho, nu = float(c.get("rho", rho)), float(c.get("nu", nu))
    print(f"rho = {rho:.1f} kg/m^3, nu = {nu:.3f}; building dispersion table ...", flush=True)
    table = DispersionTable(nu)

    cases = read_manifest(args.manifest, args.data_dir) if args.manifest else [(args.file, None, None)]
    rows = []
    for path, Et, ht in cases:
        print(f"--> {os.path.basename(path)}", flush=True)
        try:
            row = invert_file(path, table, rho, cfg, args, Et, ht)
        except Exception as exc:
            print(f"    FAILED: {exc}", flush=True)
            row = dict(file=os.path.basename(path), flags=f"failed: {exc}")
        rows.append(row)
        if "E_pred_GPa" in row:
            msg = f"    E = {row['E_pred_GPa']:.3f} GPa, h = {row['h_pred_mm']:.4f} mm"
            if "E_err_pct" in row:
                msg += f"  (E err {row['E_err_pct']:+.2f}%"
                msg += f", h err {row['h_err_pct']:+.2f}%)" if "h_err_pct" in row else ")"
            print(msg + f"  [{row['flags']}]  {row['runtime_s']:.0f} s", flush=True)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(args.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"results written to {args.out}")


if __name__ == "__main__":
    main()
