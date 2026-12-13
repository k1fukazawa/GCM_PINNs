#!/usr/bin/env python3
"""Migrating tides of the diurnal climatology (Table A2 of the paper; no training; a few minutes).

The same levels and the same method as evaluate.py are used (equatorial band +-21.5 deg, the 143 h
of the validation period, removal of a linear trend at each longitude, two-dimensional Fourier
decomposition in longitude and time). Amplitudes and times of maximum of DW1 and SW2 are obtained for
  truth : truth of the validation period (cross-check against the output of evaluate.py)
  dclim : mean field of the training period for each UT hour (diurnal climatology, 24 fields),
          placed at the times of the validation period
Output: <out>/tide_dclim.json
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="./npy")
ap.add_argument("--t_train", type=int, default=600)
ap.add_argument("--horizon", type=int, default=143)
ap.add_argument("--tide_heights", type=float, nargs="+", default=[100.0, 120.0, 130.0, 150.0])
ap.add_argument("--t0_ut", type=float, default=0.0, help="UT of data index 0 [h]")
ap.add_argument("--lon0_deg", type=float, default=0.0, help="longitude of grid index 0 [deg E]")
ap.add_argument("--out", default="../results/baselines")
args = ap.parse_args()

gt = np.load(f"{args.dir}/gt.npy", mmap_mode="r")
gz = np.load(f"{args.dir}/multilayer_gz.npy", mmap_mode="r")
H, LEV, nlat, nlon = gt.shape
rs = args.t_train
horizon = min(args.horizon, H - rs - 1)
assert rs >= 24 and horizon > 0
lev_idx = np.unique(np.round(np.linspace(0, LEV - 1, 48))).astype(int)
Z = np.asarray(gz[:, lev_idx, :, :].mean(axis=(0, 2, 3)), dtype=np.float64)
phi = -np.radians(180 * ((np.arange(nlat, dtype=np.float64) + 0.5 - 32) / 64))   # same as evaluate.py
band = np.abs(np.degrees(phi)) <= 21.5
ut_off = float((rs + 1 + args.t0_ut) % 24.0)                                     # UT of the first predicted field
ktide_map = []
for _h in args.tide_heights:
    _k = int(np.argmin(np.abs(Z - _h * 1000.0)))
    if _k not in [k for _, k in ktide_map]:
        ktide_map.append((_h, _k))


def tide_analysis(F):
    """Same as tide_analysis in evaluate.py. F: [T, nlat, nlon] -> amplitude [nlat], time of maximum [nlat] (h)."""
    Tn = F.shape[0]; tt = np.arange(Tn, dtype=np.float64)
    A = {}; PH = {}
    comps = {"D0": (0, 1), "DW1": (1, 1), "SW2": (2, 2), "DE3": (-3, 1)}
    for name, (s, om) in comps.items():
        amp = np.zeros(F.shape[1]); tmax = np.zeros(F.shape[1])
        for la in range(F.shape[1]):
            y = F[:, la, :].astype(np.float64)
            tt_c = tt - tt.mean()
            den = float((tt_c * tt_c).sum())
            slope = (y * tt_c[:, None]).sum(axis=0) / den
            inter = y.mean(axis=0)
            y = y - (inter[None, :] + slope[None, :] * tt_c[:, None])
            Ff = np.fft.fft2(y) / (Tn * y.shape[1])
            kx_s = s % y.shape[1]
            kt = int(round(om * Tn / 24.0)) % Tn
            Fp = Ff[kt, kx_s]; Fm = Ff[(Tn - kt) % Tn, kx_s]
            Fc = Fp if abs(Fp) >= abs(Fm) else Fm
            amp[la] = 2.0 * abs(Fc)
            psi = np.angle(Fc)
            tmax[la] = np.mod(-psi / (2 * np.pi * om), 1.0 / om) * 24.0
        A[name] = amp; PH[name] = tmax
    return A, PH


def circ_mean_h(x, period):
    a = np.asarray(x) * 2 * np.pi / period
    return float(np.mod(np.angle(np.exp(1j * a).mean()) * period / (2 * np.pi), period))


per = {"D0": 24.0, "DW1": 24.0, "SW2": 12.0, "DE3": 24.0}
res = {"t_train": rs, "horizon": horizon, "tides": {},
       "tide_convention": dict(step0_ut=ut_off, t0_ut=args.t0_ut, lon0_deg=args.lon0_deg, band_deg=21.5),
       "note": "dclim = mean field of the training period (index 0..t_train-1) for each UT hour, placed at the times "
               "of the validation period. Same analysis as tide_analysis in evaluate.py. truth is given for cross-checking."}
leads = np.arange(1, horizon + 1)
print(f"[i] H={H}, t_train={rs}, horizon={horizon}, step0 UT={ut_off}")
print("    height   field   DW1 amp [K]  DW1 max [h UT]   SW2 amp [K]  SW2 max [h UT]")
for req_h, k in ktide_map:
    kk = int(lev_idx[k])
    A = np.stack([np.asarray(gt[h][kk], dtype=np.float64) for h in range(0, rs + horizon + 1)])
    dcl = np.stack([A[np.arange(u, rs, 24)].mean(axis=0) for u in range(24)])   # for each UT hour (= index mod 24)
    F = {"truth": A[rs + 1: rs + horizon + 1], "dclim": np.stack([dcl[(rs + l) % 24] for l in leads])}
    td = {"height_km": float(Z[k] / 1000.0), "requested_km": float(req_h), "lev": int(k)}
    for src, f in F.items():
        Am, Ph = tide_analysis(f)
        td[src] = {}
        for name in Am:
            ut = np.mod(Ph[name] + ut_off, per[name])
            ent = dict(amp_eq=float(Am[name][band].mean()), tmax_ut_lon0_eq_h=circ_mean_h(ut[band], per[name]),
                       amp_lat=Am[name].tolist(), tmax_ut_lon0_lat=ut.tolist())
            if name in ("DW1", "SW2"):
                lt = np.mod(ut + args.lon0_deg / 15.0, per[name])
                ent["tmax_lt_eq_h"] = circ_mean_h(lt[band], per[name])
            td[src][name] = ent
        print(f"  {Z[k]/1000:6.1f} km  {src:6s}  {td[src]['DW1']['amp_eq']:10.1f}  {td[src]['DW1']['tmax_ut_lon0_eq_h']:12.1f}"
              f"  {td[src]['SW2']['amp_eq']:13.1f}  {td[src]['SW2']['tmax_ut_lon0_eq_h']:12.1f}")
    # RMSE of the equatorial-band mean temperature (for reference): dclim against the truth
    d = F["dclim"][:, band].mean(axis=1) - F["truth"][:, band].mean(axis=1)
    td["rmse_eq_dclim_K"] = float(np.sqrt((d * d).mean()))
    res["tides"][f"{req_h:.0f}km"] = td
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(f"{args.out}/tide_dclim.json", "w"), ensure_ascii=False, indent=1)
print(f"[i] saved {args.out}/tide_dclim.json")
