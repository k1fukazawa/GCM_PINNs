#!/usr/bin/env python3
"""Numbers of the paper that are not part of Tables 3-7. Run: python extra.py

  levels()     Section 3.2: levels closest to 10, 30, and 50 km (M5) against persistence, the two
               climatologies, and 24-h-lagged persistence        <- results/levels/
  residuals()  Section 4.3: RMS residuals of the predictions and of the truth <- results/residuals/
  table_a1()   Table A1: RMSE by altitude for M0-M5, M2-SZA, and M5-SZA
  table_a2()   Table A2: migrating tides, including the diurnal climatology
                                                                 <- results/baselines/tide_dclim.json
"""
import json, os, statistics as st
import numpy as np
from lib import *          # noqa: F401,F403

LV = R + 'levels/'
BASES = ('persist', 'clim', 'dclim', 'lag24')


def _first_not_below(x, y):
    """Number of leading lead times (h) for which x < y."""
    w = np.where(np.asarray(x) >= np.asarray(y))[0]
    return int(w[0]) if len(w) else len(x)


def levels(config='M5'):
    d = json.load(open(LV + 'diurnal.json'))['native']
    runs = [json.load(open(LV + f'{config}_seed{s}/results_extra3.json'))['native'] for s in range(3)]
    print(f'{config}: lead time [h] up to which the RMSE is below the baselines (mean of three seeds; per seed in brackets)')
    for h in ('0km', '10km', '30km', '50km', '80km'):
        z = runs[0][h]['height_km'] if 'height_km' in runs[0][h] else d[h]['height_km']
        for v in ('u', 'T'):
            P = np.array([r[h][v]['pred']['series']['rmse'] for r in runs])
            A = np.array([r[h][v]['pred']['series']['acc_clim'] for r in runs])
            b = {k: np.array(d[h][v][k]['rmse']) for k in BASES}
            allb = np.min([b[k] for k in BASES], axis=0)
            m = P.mean(0)
            print(f'  {z:6.1f} km {v}: persistence {_first_not_below(m, b["persist"]):3d} '
                  f'[{", ".join(str(_first_not_below(p, b["persist"])) for p in P)}]   '
                  f'four baselines {_first_not_below(m, allb):3d} [{", ".join(str(_first_not_below(p, allb)) for p in P)}]')
            for L in (6, 24, 48, 72):
                i = L - 1
                print(f'        t+{L:<2d} h  RMSE {m[i]:6.2f} ± {P[:, i].std(ddof=1):4.2f} (persistence {b["persist"][i]:6.2f})   '
                      f'ACC {A[:, i].mean():4.2f} (persistence {d[h][v]["persist"]["acc_clim"][i]:4.2f})')


def residuals():
    RS = R + 'residuals/'
    bands = ((0, 15), (15, 50), (50, 100), (100, 200), (200, 1e9))
    names = ('Ru [m/s2]', 'Rv [m/s2]', 'RT [K/s]')
    z = np.load(RS + 'M5_seed0.npz')
    zk = z['z_km']
    print('RMS residual of the truth (143 h)')
    for lo, hi in bands:
        m = (zk >= lo) & (zk < hi)
        print(f'  {lo:>3.0f}-{"" if hi > 1e6 else int(hi):<4} km  ' +
              '  '.join(f'{n}: {np.sqrt((z["rms_truth"][i][:, m] ** 2).mean()):.1e}' for i, n in enumerate(names)))
    print('Ratio of the RMS residual of the prediction to that of the truth (first 24 h; mean of three seeds)')
    for c in ('M5', 'M5-P0', 'M5-8E', 'M5-P0-8E'):
        zs = [np.load(RS + f'{c}_seed{s}.npz') for s in range(3)]
        for i, n in enumerate(names):
            row = []
            for lo, hi in bands:
                m = (zk >= lo) & (zk < hi)
                row.append(st.mean(float(np.sqrt((q['rms_pred'][i][:24][:, m] ** 2).mean() /
                                                  (q['rms_truth'][i][:24][:, m] ** 2).mean())) for q in zs))
            print(f'  {c:9s} {n:10s} ' + '  '.join(f'{x:8.2f}' for x in row))
    u = np.sqrt((z['rms_truth'][0][:, zk < 50] ** 2).mean())
    print(f'RMS residual of the truth, Ru below 50 km: {u:.1e} m/s2 = {u * 3600:.0f} m/s per hour')


def table_a1():
    rows = []
    for h, hn in (('0km', 'Surface'), ('100km', '100 km'), ('200km', '200 km'), ('300km', '300 km')):
        f = '%.1f / %.1f' if h == '0km' else '%.0f / %.0f'
        for L in (12, 72):
            r = [hn if L == 12 else '', 't+%d h' % L]
            for b in ('persist', 'clim', 'dclim'):
                r.append(f % (dser(h, 'u', b)[L - 1], dser(h, 'T', b)[L - 1]))
            for g in ('M0', 'M1', 'M2', 'M3', 'M4', 'M5', 'M2-SZA', 'M5-SZA'):
                r.append(f % (st.mean(vals(g, h, 'u', L)), st.mean(vals(g, h, 'T', L))))
            rows.append(r)
    return rows


def table_a2():
    td = json.load(open(R + 'baselines/tide_dclim.json'))['tides']
    rows = []
    for key in ('100km', '120km', '130km', '150km'):
        tr = E['M5', 0]['tides'][key]['truth']
        zkm = E['M5', 0]['tides'][key]['height_km']
        dc = td[key]['dclim']

        def rng(g, name, q, f='%.1f'):
            x = [E[g, s]['tides'][key]['pred'][name][q] for s in seeds(g)]
            return (f + '–' + f) % (min(x), max(x))
        for name, q, lab in (('DW1', 'amp_eq', 'DW1 amplitude [K]'), ('DW1', 'tmax_ut_lon0_eq_h', 'DW1 phase [h UT]'),
                             ('SW2', 'amp_eq', 'SW2 amplitude [K]')):
            r = ['%.1f km' % zkm if lab.startswith('DW1 amp') else '', lab, '%.1f' % tr[name][q], '%.1f' % dc[name][q]]
            for g in ('M2', 'M5', 'M2-SZA', 'M5-SZA'):
                if q != 'amp_eq' and max(E[g, s]['tides'][key]['pred'][name]['amp_eq'] for s in seeds(g)) < 0.2 * tr[name]['amp_eq']:
                    r.append('–')
                else:
                    r.append(rng(g, name, q))
            rows.append(r)
    return rows


if __name__ == '__main__':
    levels()
    residuals()
    for t in (table_a1, table_a2):
        print(t.__name__)
        for r in t():
            print('  ', ' | '.join(r))
