#!/usr/bin/env python3
"""Training of the autoregressive PINN surrogate (all configurations of the paper).

State: u, v, omega (pressure vertical velocity of the GCM output, hPa/s), T and
ln Ps on 48 of the 150 GCM levels. The network (3D CNN, see eval_extra.py for the
same definition) predicts the 1-h increment of the normalized state.

Main options
  --common_norm            normalization shared by all levels (M0); default is level-wise
  --use_terrain            surface height as a seventh input channel (M3 onward)
  --solar                  three solar input channels (cos SZA, sin/cos of local mean solar time)
  --w_var omega            convert omega to the geometric vertical velocity
                           w = -omega R T / (p g) in the physics residual and in the
                           kinematic boundary condition (default)
  --omega_to_pa 100        factor from the unit of the data (hPa/s) to Pa/s
  --bc_level 1             level (index within the 48 levels) of the kinematic boundary
                           condition; omega at level 0 is zero in the GCM output
  --inc_norm               weighting of the data loss by (sigma / RMS increment)^2 (M5)
  --lambda_phys, --w_bc, --w_mass, --w_terr, --w_wind_mass, --w_zonal,
  --w_spec, --w_spec_high  weights of the loss terms (0 switches a term off)
  --resid_eval <ckpt>      no training: 143-h prediction from the checkpoint and the residuals of
                           the physics loss (same definition as in training) for the prediction
                           and for the truth -> <outdir>/resid.npz (Section 4.3 of the paper)
The command line of every configuration is listed in jobs/ and in README.md.
Console messages are kept as in the archived runs of the paper.

Version 2.2.0: the summary printed at the end of training and written to results.json
(surface_rmse, diagnostics) compares the prediction after h steps with the truth at the same
time. Up to version 2.1.0 this summary used the truth one hour earlier; the metrics of the
paper come from evaluate.py and are not affected.
"""
import argparse, contextlib, gc, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
(R_D, OMEGA, R_EARTH, HOUR) = (287.0, 7.2921e-05, 6371000.0, 3600.0)
(G, CP) = (9.80665, 1004.0)
KINT_GCM = 20
PSIGML_HPA = [1000.0, 995.0, 990.0, 980.0, 970.0, 950.0, 930.0, 900.0, 850.0, 800.0, 750.0, 700.0, 640.0, 580.0, 520.0, 460.0, 400.0, 340.0, 280.0, 220.0, 180.1207657, 147.4704101, 120.7385599, 98.85237211, 80.93347706, 66.26272662, 54.25133207, 44.41723396, 36.36575541, 29.77376231, 24.37669484, 19.95794972, 16.34018721, 13.37821378, 10.95315504, 8.967684875, 7.342119391, 6.011218938, 4.921569808, 4.029440556, 3.299026901, 2.701014779, 2.211403864, 1.810544351, 1.48234834, 1.213644173, 0.9936478074, 0.8135300176, 0.666062044, 0.5453254789, 0.44647474, 0.3655426001, 0.2992809683, 0.2450305325, 0.2006140324, 0.1642488778, 0.1344756074, 0.1100993154, 0.09014169538, 0.07380177814, 0.06042378539, 0.04947081132, 0.04050327461, 0.03316127652, 0.0271501569, 0.0222286684, 0.01819929442, 0.01490032203, 0.01219935188, 0.009987984548, 0.008177470111, 0.006695146262, 0.005481522141, 0.00448789075, 0.003674374174, 0.003008323134, 0.002463006665, 0.002016539302, 0.001651002741, 0.001351726718, 0.001106700234, 0.0009060895157, 0.0007418433515, 0.0006073699658, 0.0004972724695, 0.0004071322635, 0.0003333317047, 0.0002729089176, 0.0002234389236, 0.0001829363182, 0.0001497755896, 0.0001226258812, 0.0001003975801, 8.219858636e-05, 6.729851051e-05, 5.509936019e-05, 4.511154066e-05, 3.693420566e-05, 3.023917001e-05, 2.475773844e-05, 2.026992184e-05, 1.659560837e-05, 1.358733494e-05, 1.112436897e-05, 9.107862981e-06, 7.456887518e-06, 6.105183133e-06, 4.998501184e-06, 4.092426639e-06, 3.350595544e-06, 2.743235613e-06, 2.245971359e-06, 1.838845822e-06, 1.505519625e-06, 1.232615216e-06, 1.009179984e-06, 8.262466885e-07, 6.764735735e-07, 5.538497183e-07, 4.534537969e-07, 3.712565687e-07, 3.0395917e-07, 2.488607202e-07, 2.037499249e-07, 1.668163294e-07, 1.36577659e-07, 1.118203296e-07, 9.155074267e-08, 7.495540849e-08, 6.136829804e-08, 5.024411287e-08, 4.113640037e-08, 3.367963605e-08, 2.757455379e-08, 2.257613519e-08, 1.848377617e-08, 1.513323598e-08, 1.239004569e-08, 1.014411144e-08, 8.305295997e-09, 6.799801246e-09, 5.567206395e-09, 4.558043085e-09, 3.731810047e-09, 3.05534765e-09, 2.501507083e-09, 2.048060778e-09, 1.676810343e-09, 1.372856195e-09, 1.123999586e-09, 9.202530276e-10]
COS_POLE_MIN = 0.05
(T_MIN_K, T_MAX_K) = (120.0, 1500.0)
(PS_MIN_HPA, PS_MAX_HPA) = (300.0, 1200.0)
USE_BF16 = False
CH_LAST = False

class ConvBlock3D(nn.Module):

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.p = k // 2
        self.conv = nn.Conv3d(cin, cout, k, padding=0)

    def forward(self, x):
        x = F.pad(x, (self.p, self.p, 0, 0, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, self.p, self.p, self.p, self.p), mode='replicate')
        if CH_LAST:
            x = x.to(memory_format=torch.channels_last_3d)
        return F.silu(self.conv(x))

class Full3DStepper(nn.Module):

    def __init__(self, in_ch=7, ch=(24, 48, 32)):
        super().__init__()
        (layers, prev) = ([], in_ch)
        for c in ch:
            layers.append(ConvBlock3D(prev, c))
            prev = c
        self.enc = nn.Sequential(*layers)
        self.head3d = nn.Conv3d(prev, 4, 1)
        self.head2d = nn.Sequential(nn.Conv3d(prev, 16, 1), nn.SiLU())
        self.head2d_conv = nn.Conv2d(16, 1, 3, padding=0)

    def forward(self, x):
        if CH_LAST:
            x = x.to(memory_format=torch.channels_last_3d)
        f = self.enc(x)
        d3d = self.head3d(f)
        g = self.head2d(f).mean(dim=2)
        g = torch.nn.functional.pad(g, (1, 1, 0, 0), mode='circular')
        g = torch.nn.functional.pad(g, (0, 0, 1, 1), mode='replicate')
        d2d = self.head2d_conv(g)
        return (d3d.contiguous(), d2d.contiguous())

def grad_lon(f, dtheta):
    return (torch.roll(f, -1, dims=-1) - torch.roll(f, 1, dims=-1)) / (2 * dtheta)

def grad_lat(f, dphi):
    g = torch.zeros_like(f)
    g[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / (2 * dphi)
    g[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / dphi
    g[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / dphi
    return g

def grad_z(f, z):
    g = torch.zeros_like(f)
    g[..., 1:-1, :, :] = (f[..., 2:, :, :] - f[..., :-2, :, :]) / (z[2:] - z[:-2])[None, None, :, None, None]
    g[..., 0, :, :] = (f[..., 1, :, :] - f[..., 0, :, :]) / (z[1] - z[0])
    g[..., -1, :, :] = (f[..., -1, :, :] - f[..., -2, :, :]) / (z[-1] - z[-2])
    return g

def smooth2d(f):
    left = torch.roll(f, 1, dims=-1)
    right = torch.roll(f, -1, dims=-1)
    up = torch.cat([f[..., 1:, :], f[..., -1:, :]], dim=-2)
    dn = torch.cat([f[..., :1, :], f[..., :-1, :]], dim=-2)
    return 0.25 * (left + right + up + dn)

def hypsometric_p(p_s, T, z):
    T_layer = 0.5 * (T[:, :, :-1] + T[:, :, 1:])
    T_layer = T_layer.clamp(min=T_MIN_K, max=T_MAX_K)
    dz = (z[1:] - z[:-1])[None, None, :, None, None]
    dlnp = -(G / R_D) * dz / T_layer
    cum = torch.cumsum(dlnp, dim=2).clamp(min=-80.0, max=0.0)
    lnp_s = torch.log(p_s + 1e-06)
    lnp = torch.cat([lnp_s[:, :, None], lnp_s[:, :, None] + cum], dim=2)
    return torch.exp(lnp)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/user/workspace/PINN')
    ap.add_argument('--train_days', type=int, default=2)
    ap.add_argument('--rollout_start', type=int, default=None)
    ap.add_argument('--levels', type=int, default=24)
    ap.add_argument('--level_weight_scale_km', type=float, default=40.0)
    ap.add_argument('--u_weight', type=float, default=1.0)
    ap.add_argument('--v_weight', type=float, default=1.0)
    ap.add_argument('--w_weight', type=float, default=1.0)
    ap.add_argument('--T_weight', type=float, default=1.3)
    ap.add_argument('--Ps_weight', type=float, default=1.8)
    ap.add_argument('--use_terrain', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--bc_lower', type=str, default='kinematic', choices=['kinematic', 'flat', 'none'])
    ap.add_argument('--bc_upper', type=str, default='flat', choices=['flat', 'none'])
    ap.add_argument('--w_bc', type=float, default=0.3)
    ap.add_argument('--level_weight_floor', type=float, default=0.1)
    ap.add_argument('--w_terr', type=float, default=0.1)
    ap.add_argument('--w_wind_mass', type=float, default=0.3)
    ap.add_argument('--w_zonal', type=float, default=0.3)
    ap.add_argument('--w_spec_high', type=float, default=0.1)
    ap.add_argument('--top_boost', type=float, default=1.0)
    ap.add_argument('--top_levels', type=int, default=5)
    ap.add_argument('--w_spec', type=float, default=0.05)
    ap.add_argument('--w_mass', type=float, default=0.5)
    ap.add_argument('--mass_fix', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--mass_fix_cosphi', action='store_true')
    ap.add_argument('--inference_hypervisc', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--calibrate', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cal_hours', type=int, default=24)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--ch', type=int, nargs='+', default=[24, 48, 32])
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--epochs_per_stage', type=int, default=3)
    ap.add_argument('--rollouts', type=int, nargs='+', default=[1, 4, 8])
    ap.add_argument('--lambda_phys', type=float, default=0.03)
    ap.add_argument('--causal_eps', type=float, default=0.03)
    ap.add_argument('--friction_coef', type=float, default=0.0002)
    ap.add_argument('--noise', type=float, default=0.05)
    ap.add_argument('--clip_inc', type=float, default=1.0)
    ap.add_argument('--hypervisc', type=float, default=0.05)
    ap.add_argument('--bptt_steps', type=int, default=2)
    ap.add_argument('--inc_norm', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--inc_boost_max', type=float, default=50.0)
    ap.add_argument('--finetune_massfix', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--ema_decay', type=float, default=0.999)
    ap.add_argument('--amp', type=str, default='fp32', choices=['fp32', 'bf16'])
    ap.add_argument('--channels_last', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--resume', type=str, default=None)
    ap.add_argument('--save_every', type=int, default=0)
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--outdir', type=str, default='./full3d_v17_out')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--w_var', type=str, default='omega', choices=['omega', 'raw'])
    ap.add_argument('--omega_to_pa', type=float, default=100.0)
    ap.add_argument('--bc_level', type=int, default=0)
    ap.add_argument('--common_norm', action='store_true')
    ap.add_argument('--solar', action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument('--time_origin', type=str, default='2020-01-01T00:00:00+00:00')
    ap.add_argument('--data_start_hour', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resid_eval', type=str, default='')
    ap.add_argument('--resid_horizon', type=int, default=143)
    args = ap.parse_args()
    if args.resid_eval:
        _ck = torch.load(args.resid_eval, map_location='cpu', weights_only=False)
        _keep = ('dir', 'outdir', 'threads', 'resid_eval', 'resid_horizon', 'tag', 'resume', 'compile', 'amp', 'channels_last', 'save_every', 'quick', 'rollout_start')
        for (_k, _v) in _ck['args'].items():
            if _k not in _keep and hasattr(args, _k):
                setattr(args, _k, _v)
        print(f'[resid] 設定を {args.resid_eval} から読み込み（lambda_phys={args.lambda_phys}, epochs_per_stage={args.epochs_per_stage}, seed={args.seed}）')
    if args.quick:
        (args.levels, args.stride) = (16, 4)
        args.ch = [16, 32]
        (args.epochs_per_stage, args.rollouts) = (1, [1, 3])
    if args.amp == 'bf16':
        try:
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                _ = torch.relu(torch.randn(4, 8))
        except Exception as e:
            print(f'[warn] bf16 autocast が使えないため fp32 にフォールバックします: {e}')
            args.amp = 'fp32'
    if args.channels_last and (not hasattr(torch, 'channels_last_3d')):
        print('[warn] torch.channels_last_3d が存在しないため channels_last を無効化します')
        args.channels_last = False
    if args.compile and (not hasattr(torch, 'compile')):
        print('[warn] torch.compile が存在しないため compile を無効化します')
        args.compile = False
    global USE_BF16, CH_LAST
    USE_BF16 = args.amp == 'bf16'
    CH_LAST = args.channels_last
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    nthr = args.threads if args.threads > 0 else max(1, os.cpu_count() or 1)
    torch.set_num_threads(nthr)
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    print(f'[i] torch={torch.__version__}, threads={nthr}, amp={args.amp}, channels_last={CH_LAST}, compile={args.compile}')
    gu = np.load(f'{args.dir}/gu.npy', mmap_mode='r')
    gv = np.load(f'{args.dir}/gv.npy', mmap_mode='r')
    gw = np.load(f'{args.dir}/gw.npy', mmap_mode='r')
    gt = np.load(f'{args.dir}/gt.npy', mmap_mode='r')
    gp = np.load(f'{args.dir}/gp.npy', mmap_mode='r')
    gz = np.load(f'{args.dir}/multilayer_gz.npy', mmap_mode='r')
    (H, LEV, LAT, LON) = gu.shape
    lev_idx = np.unique(np.round(np.linspace(0, LEV - 1, args.levels))).astype(int)
    lat_idx = np.arange(0, LAT, args.stride)
    lon_idx = np.arange(0, LON, args.stride)
    (L, nlat, nlon) = (len(lev_idx), len(lat_idx), len(lon_idx))

    def sub(a):
        return np.ascontiguousarray(a[:, lev_idx][:, :, lat_idx][:, :, :, lon_idx])
    U = sub(gu)
    V = sub(gv)
    W = sub(gw)
    T = sub(gt)
    PS = np.ascontiguousarray(gp[:, lat_idx][:, :, lon_idx])
    Z = gz[:, lev_idx, :, :].mean(axis=(0, 2, 3))
    zs_full = np.asarray(gz[0, 0, :, :], dtype=np.float32)
    zs2 = np.ascontiguousarray(zs_full[lat_idx][:, lon_idx])
    (zs_mean, zs_std) = (float(zs2.mean()), float(zs2.std() + 1e-09))
    zsfc_t = torch.tensor(((zs2 - zs_mean) / zs_std).astype(np.float32))
    zs_phys_t = torch.tensor(zs2)[None, None]
    print(f'[i] 地形チャネル: z_sfc = {zs2.min():.0f}〜{zs2.max():.0f} m (std={zs_std:.0f} m)')
    T_tr = args.train_days * 24

    def zs_level(a):
        m = a[:T_tr].mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        s = a[:T_tr].std(axis=(0, 2, 3), keepdims=True).astype(np.float32) + 1e-08
        if args.common_norm:
            mg = float(m.mean())
            vg = float((s.astype(np.float64) ** 2 + m.astype(np.float64) ** 2).mean() - mg * mg)
            sg = math.sqrt(max(vg, 0.0)) + 1e-08
            m = np.full_like(m, mg)
            s = np.full_like(s, sg)
        return (((a - m) / s).astype(np.float32), m, s)
    (Uz, mU, sU) = zs_level(U)
    (Vz, mV, sV) = zs_level(V)
    (Wz, mW, sW) = zs_level(W)
    (Tz, mT, sT) = zs_level(T)
    PSin = np.log(np.clip(PS, 1.0, None))
    mP = float(PSin[:T_tr].mean())
    sP = float(PSin[:T_tr].std()) + 1e-08
    Pz = ((PSin - mP) / sP).astype(np.float32)
    zfeat = (Z - Z.mean()) / (Z.std() + 1e-09)

    def inc_stats(getter, nlev):
        s2 = np.zeros(nlev)
        n = 0
        for s0 in range(0, T_tr - 1, 48):
            e = min(s0 + 48, T_tr)
            a = np.stack([getter(h) for h in range(s0, e)]).astype(np.float32)
            d = a[1:] - a[:-1]
            s2 += (d * d).astype(np.float64).mean(axis=(0, 2, 3)) * d.shape[0]
            n += d.shape[0]
        return np.sqrt(np.maximum(s2 / max(n, 1), 1e-12)).astype(np.float32)
    sUinc = inc_stats(lambda h: U[h], L)
    sVinc = inc_stats(lambda h: V[h], L)
    sWinc = inc_stats(lambda h: W[h], L)
    sTinc = inc_stats(lambda h: T[h], L)
    PSin_tr = np.asarray(PSin[:T_tr], dtype=np.float32)
    sPinc = float(np.sqrt(np.mean((PSin_tr[1:].astype(np.float64) - PSin_tr[:-1].astype(np.float64)) ** 2)))
    del PSin_tr
    sU0_surf = float(np.asarray(sU).reshape(-1)[0])
    sT0_surf = float(np.asarray(sT).reshape(-1)[0])
    print(f'[i] 増分 RMS (地表/最上端): u {sUinc[0]:.3g}/{sUinc[-1]:.3g}, T {sTinc[0]:.3g}/{sTinc[-1]:.3g}, lnPs {sPinc:.3g} | 場のstd/増分RMS 比 (地表): u {sU0_surf / sUinc[0]:.4g}, T {sT0_surf / sTinc[0]:.4g}, Ps(lnPs) {sP / sPinc:.4g}')
    zfeat_t = torch.tensor(zfeat.astype(np.float32))
    z_t = torch.tensor(Z.astype(np.float32))
    wlev = np.ones(L, dtype=np.float32)
    if args.level_weight_scale_km > 0:
        wlev = np.exp(-(Z / 1000.0) / args.level_weight_scale_km).astype(np.float32)
        if args.level_weight_floor > 0:
            wlev = np.maximum(wlev, args.level_weight_floor * wlev.max())
        wlev = wlev / wlev.mean()
    if args.top_boost != 1.0 and args.top_levels > 0:
        wlev[-args.top_levels:] = wlev[-args.top_levels:] * args.top_boost
        wlev = wlev / wlev.mean()
    wlev_t = torch.tensor(wlev.astype(np.float32))[None, None, :, None, None]
    mU_t = torch.tensor(mU.astype(np.float32)).reshape(1, 1, L, 1, 1)
    sU_t = torch.tensor(sU.astype(np.float32)).reshape(1, 1, L, 1, 1)
    phi17 = -np.radians(180 * ((lat_idx.astype(np.float64) + 0.5 - 32) / 64))
    wcos2d_t = torch.tensor(np.cos(phi17).astype(np.float32))[None, None, :, None]
    if args.inc_norm:

        def _boost(s_std, s_inc):
            s1 = np.asarray(s_std).reshape(-1)
            b = (s1.astype(np.float64) / np.asarray(s_inc).reshape(-1).astype(np.float64)) ** 2
            return np.clip(b, 1.0, args.inc_boost_max).astype(np.float32)
        wu2_t = torch.tensor(_boost(sU, sUinc)).reshape(1, 1, L, 1, 1)
        wv2_t = torch.tensor(_boost(sV, sVinc)).reshape(1, 1, L, 1, 1)
        ww2_t = torch.tensor(_boost(sW, sWinc)).reshape(1, 1, L, 1, 1)
        wt2_t = torch.tensor(_boost(sT, sTinc)).reshape(1, 1, L, 1, 1)
        wPs2 = float(min((sP / max(sPinc, 1e-12)) ** 2, args.inc_boost_max))
        print(f'[i] inc_norm: boost u {wu2_t[0, 0, 0, 0, 0]:.2g}/{wu2_t[0, 0, -1, 0, 0]:.2g}, T {wt2_t[0, 0, 0, 0, 0]:.2g}/{wt2_t[0, 0, -1, 0, 0]:.2g}, Ps {wPs2:.2g} (cap {args.inc_boost_max:g})')
    else:
        wu2_t = wv2_t = ww2_t = wt2_t = torch.ones(1, 1, L, 1, 1)
        wPs2 = 1.0
    mV_t = torch.tensor(mV.astype(np.float32)).reshape(1, 1, L, 1, 1)
    sV_t = torch.tensor(sV.astype(np.float32)).reshape(1, 1, L, 1, 1)
    mW_t = torch.tensor(mW.astype(np.float32)).reshape(1, 1, L, 1, 1)
    sW_t = torch.tensor(sW.astype(np.float32)).reshape(1, 1, L, 1, 1)
    mT_t = torch.tensor(mT.astype(np.float32)).reshape(1, 1, L, 1, 1)
    sT_t = torch.tensor(sT.astype(np.float32)).reshape(1, 1, L, 1, 1)
    theta = 2 * np.pi * (lon_idx.astype(np.float32) + 0.5) / LON
    phi = -np.radians(180 * ((lat_idx.astype(np.float32) + 0.5 - 32) / 64))
    dtheta = float(2 * np.pi / LON) * args.stride
    dphi = float(phi[1] - phi[0])
    wcos2d = torch.tensor(np.cos(phi).astype(np.float32))[:, None]
    cos_phi = torch.tensor(np.cos(phi).astype(np.float32))
    sin_phi = torch.tensor(np.sin(phi).astype(np.float32))
    tan_phi = torch.tensor(np.tan(phi).astype(np.float32))
    fric_mask = torch.zeros(1, 1, L, 1, 1)
    fric_mask[0, 0, 0] = 1.0
    cos_min = torch.clamp(cos_phi, min=COS_POLE_MIN)
    dzs_th = grad_lon(zs_phys_t, dtheta) / (R_EARTH * cos_min)[None, None, :, None]
    dzs_ph = grad_lat(zs_phys_t, dphi) / R_EARTH
    mU0 = float(mU_t[0, 0, 0, 0, 0])
    sU0 = float(sU_t[0, 0, 0, 0, 0])
    mV0 = float(mV_t[0, 0, 0, 0, 0])
    sV0 = float(sV_t[0, 0, 0, 0, 0])
    mT0 = float(mT_t[0, 0, 0, 0, 0])
    sT0 = float(sT_t[0, 0, 0, 0, 0])
    mW0 = float(mW_t[0, 0, 0, 0, 0])
    sW0 = float(sW_t[0, 0, 0, 0, 0])
    mWtop = float(mW_t[0, 0, -1, 0, 0])
    sWtop = float(sW_t[0, 0, -1, 0, 0])
    dth_bc = dzs_th[0, 0]
    dph_bc = dzs_ph[0, 0]
    dzs_mag = torch.sqrt(dzs_th ** 2 + dzs_ph ** 2) * R_EARTH
    gnorm = (dzs_mag / (dzs_mag.max() + 1e-12)).clamp(0.0, 1.0)[0, 0]
    OMEGA_TO_W = args.w_var == 'omega'
    _ps = np.asarray(PSIGML_HPA, dtype=np.float64)
    assert LEV + 1 == len(_ps), f'PSIGML 表（{len(_ps) - 1} 層）とデータの層数 {LEV} が一致しません'
    _pint = _ps[KINT_GCM - 1]
    _sigml = (_ps - _pint) / (_ps[0] - _pint)

    def _half_ab(K0):
        if K0 <= KINT_GCM - 1:
            return (_pint * (1.0 - _sigml[K0]), _sigml[K0])
        return (_ps[K0], 0.0)
    _aL = np.array([_half_ab(int(k))[0] for k in lev_idx])
    _bL = np.array([_half_ab(int(k))[1] for k in lev_idx])
    _aU = np.array([_half_ab(int(k) + 1)[0] for k in lev_idx])
    _bU = np.array([_half_ab(int(k) + 1)[1] for k in lev_idx])
    aL_t = torch.tensor((_aL * 100.0).astype(np.float32)).reshape(1, 1, L, 1, 1)
    bL_t = torch.tensor(_bL.astype(np.float32)).reshape(1, 1, L, 1, 1)
    aU_t = torch.tensor((_aU * 100.0).astype(np.float32)).reshape(1, 1, L, 1, 1)
    bU_t = torch.tensor(_bU.astype(np.float32)).reshape(1, 1, L, 1, 1)

    def p_level_pa(ps_pa):
        p5 = ps_pa[:, :, None]
        return torch.sqrt(((aL_t + bL_t * p5) * (aU_t + bU_t * p5)).clamp(min=1e-20))

    def w_geo_np(h, k=0):
        ps_pa = np.clip(PS[h].astype(np.float64), PS_MIN_HPA, PS_MAX_HPA) * 100.0
        pk_ = np.sqrt((_aL[k] * 100.0 + _bL[k] * ps_pa) * (_aU[k] * 100.0 + _bU[k] * ps_pa))
        return -(W[h, k].astype(np.float64) * args.omega_to_pa) * R_D * np.clip(T[h, k].astype(np.float64), T_MIN_K, T_MAX_K) / (pk_ * G)
    _hs = np.unique(np.linspace(0, T_tr - 1, min(48, T_tr)).astype(int))
    _dth = dth_bc.numpy().astype(np.float64)
    _dph = dph_bc.numpy().astype(np.float64)
    kb = int(args.bc_level)
    mUb = float(mU_t[0, 0, kb, 0, 0])
    sUb = float(sU_t[0, 0, kb, 0, 0])
    mVb = float(mV_t[0, 0, kb, 0, 0])
    sVb = float(sV_t[0, 0, kb, 0, 0])
    mWb = float(mW_t[0, 0, kb, 0, 0])
    sWb = float(sW_t[0, 0, kb, 0, 0])
    mTb = float(mT_t[0, 0, kb, 0, 0])
    sTb = float(sT_t[0, 0, kb, 0, 0])
    _wk = np.stack([U[h, kb].astype(np.float64) * _dth + V[h, kb].astype(np.float64) * _dph for h in _hs])
    _wr = np.stack([W[h, kb].astype(np.float64) for h in _hs])
    _wg = np.stack([w_geo_np(h, kb) for h in _hs])
    sWg0 = float(_wg.std() + 1e-12)
    _mask = (np.cos(phi)[:, None] > COS_POLE_MIN) & np.ones_like(_dth, dtype=bool)
    _c = float(np.corrcoef(_wg[:, _mask].ravel(), _wk[:, _mask].ravel())[0, 1])
    _slope = float((_wg[:, _mask] * _wk[:, _mask]).sum() / ((_wk[:, _mask] ** 2).sum() + 1e-30))
    _r_raw = float((((_wr - _wk) / sWb) ** 2).mean())
    _r_geo = float((((_wg - _wk) / sWg0) ** 2).mean())
    print(f'[v18] w_var={args.w_var} omega_to_pa={args.omega_to_pa:g} bc_level={kb} (z={Z[kb] / 1000:.2f} km) | std(gw)={_wr.std():.3e}, std(w_geo)={sWg0:.3e} m/s, std(u.grad zs)={_wk.std():.3e} m/s | corr(w_geo, u.grad zs)={_c:+.3f}, slope={_slope:.3f}')
    print(f'[v18] 真値の運動学的残差（規格化・二乗平均）: 変換なし={_r_raw:.3e}, 変換あり={_r_geo:.3e}')

    def bc_losses(u_n, v_n, w_n, dw_n=None, dwtop_n=None, t_n=None, p_n=None):
        zero = torch.zeros((), device=u_n.device)
        tot = zero
        if args.bc_lower != 'none':
            u0 = u_n[:, :, 0] * sU0 + mU0
            v0 = v_n[:, :, 0] * sV0 + mV0
            w0 = w_n[:, :, 0] * sW0 + mW0
            if args.bc_lower == 'kinematic':
                wkin = u0 * dth_bc + v0 * dph_bc
                if OMEGA_TO_W and t_n is not None and (p_n is not None):
                    ub = u_n[:, :, kb] * sUb + mUb
                    vb = v_n[:, :, kb] * sVb + mVb
                    wb = w_n[:, :, kb] * sWb + mWb
                    tb = (t_n[:, :, kb] * sTb + mTb).clamp(min=T_MIN_K, max=T_MAX_K)
                    ps0 = torch.exp((p_n * sP + mP).clamp(min=math.log(PS_MIN_HPA), max=math.log(PS_MAX_HPA))) * 100.0
                    pkb = torch.sqrt((float(_aL[kb]) * 100.0 + float(_bL[kb]) * ps0) * (float(_aU[kb]) * 100.0 + float(_bU[kb]) * ps0))
                    wbg = -(wb * args.omega_to_pa) * R_D * tb / (pkb * G)
                    rl = ((wbg - (ub * dth_bc + vb * dph_bc)) / sWg0) ** 2
                else:
                    rl = ((w0 - wkin) / sW0) ** 2
            else:
                rl = (w0 / sW0) ** 2
            tot = tot + rl.mean()
            if dw_n is not None:
                tot = tot + (dw_n ** 2).mean()
        if args.bc_upper == 'flat':
            wtop = w_n[:, :, -1] * sWtop + mWtop
            tot = tot + ((wtop / sWtop) ** 2).mean()
            if dwtop_n is not None:
                tot = tot + (dwtop_n ** 2).mean()
        return tot
    hann_t = torch.hann_window(nlat).float()

    def logspec(fx):
        h = hann_t.view([1] * (fx.dim() - 2) + [nlat, 1])
        Ff = torch.fft.rfft2(fx * h, norm='ortho')
        return torch.log(Ff.abs() ** 2 + 1e-12)

    def spec3(p_, t_):
        return ((logspec(p_) - logspec(t_)) ** 2 * wlev_t).mean()

    def spec2(p_, t_):
        return ((logspec(p_) - logspec(t_)) ** 2).mean()
    ky_ = torch.abs(torch.fft.fftfreq(nlat))[:, None]
    kx_ = torch.fft.rfftfreq(nlon)[None, :]
    kr_ = torch.sqrt(ky_ ** 2 + kx_ ** 2)
    mask_hi = (kr_ >= kr_.median()).float()

    def spec3_hi(p_, t_):
        e = ((logspec(p_) - logspec(t_)) ** 2 * wlev_t).mean(dim=(0, 1))
        return (e * mask_hi).sum() / (mask_hi.sum() * e.shape[0] + 1e-12)

    def spec2_hi(p_, t_):
        e = (logspec(p_) - logspec(t_)) ** 2
        return (e * mask_hi).sum() / (mask_hi.sum() * e.shape[0] + 1e-12)
    in_ch = (7 if args.use_terrain else 6) + (3 if args.solar else 0)
    model = Full3DStepper(in_ch=in_ch, ch=tuple(args.ch))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema_state = None
    if args.ema_decay > 0:
        ema_state = {k: v.detach().clone() for (k, v) in model.state_dict().items()}

    def update_ema():
        d = args.ema_decay
        for (k, v) in model.state_dict().items():
            ema_state[k] = d * ema_state[k] + (1 - d) * v.detach()

    def smooth_incs(d3d, d2d, use_hv=True):
        if args.hypervisc > 0 and use_hv:
            d3d = d3d - args.hypervisc * (d3d - smooth2d(d3d))
            d2d = d2d - args.hypervisc * (d2d - smooth2d(d2d))
        if args.clip_inc > 0:
            d3d = torch.clamp(d3d, -args.clip_inc, args.clip_inc)
            d2d = torch.clamp(d2d, -args.clip_inc, args.clip_inc)
        return (d3d, d2d)

    def forward_model(x):
        if USE_BF16:
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                return model(x)
        return model(x)
    resume_si = resume_ep = resume_eg = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        if args.ema_decay > 0 and ck.get('ema') is not None:
            ema_state = ck['ema']
        resume_si = ck.get('si', 0)
        resume_ep = ck.get('ep', 0)
        resume_eg = ck.get('ep_global', 0)
        print(f'[i] 再開: si={resume_si} ep={resume_ep} ep_global={resume_eg}')
    if args.compile:
        model = torch.compile(model)
    if args.solar:
        from solar_geometry import geometry as _sol_geom
        _slat = 90.0 - 180.0 * (np.arange(nlat) + 0.5) / nlat
        _slon = 360.0 * (np.arange(nlon) + 0.5) / nlon
        _sol_cache = {}

        def solar_t(hour):
            key = float(hour)
            g = _sol_cache.get(key)
            if g is None:
                g = torch.as_tensor(_sol_geom(args.data_start_hour + key, _slat, _slon, args.time_origin), dtype=torch.float32)
                _sol_cache[key] = g
            return g

    def build_input(u_n, v_n, w_n, t_n, p_n, hour=None):
        B = u_n.shape[0]
        ps = p_n[:, :, None].expand(B, 1, L, nlat, nlon)
        zf = zfeat_t[None, None, :, None, None].expand(B, 1, L, nlat, nlon)
        chans = [u_n, v_n, w_n, t_n, ps, zf]
        if args.use_terrain:
            chans.append(zsfc_t[None, None, None].expand(B, 1, L, nlat, nlon))
        if args.solar:
            if hour is None:
                raise ValueError('--solar のとき build_input には入力状態の時刻 index が要る')
            chans.append(solar_t(hour)[None, :, None].expand(B, 3, L, nlat, nlon).to(dtype=u_n.dtype, device=u_n.device))
        return torch.cat(chans, dim=1)

    def fields(u_n, v_n, w_n, t_n, p_n):
        u = u_n * sU_t + mU_t
        v = v_n * sV_t + mV_t
        w = w_n * sW_t + mW_t
        t = (t_n * sT_t + mT_t).clamp(min=T_MIN_K, max=T_MAX_K)
        lnps = (p_n * sP + mP).clamp(min=math.log(PS_MIN_HPA), max=math.log(PS_MAX_HPA))
        ps = torch.exp(lnps) * 100.0
        pk = hypsometric_p(ps, t, z_t)
        if OMEGA_TO_W:
            w = -(w * args.omega_to_pa) * R_D * t / (p_level_pa(ps) * G)
        rho = pk / (R_D * t.clamp(min=150.0))
        r = R_EARTH + z_t[None, None, :, None, None]
        inv_r = 1.0 / r
        cos = cos_phi[None, None, None, :, None]
        inv_rc = inv_r / cos.clamp(min=COS_POLE_MIN)
        tan = tan_phi[None, None, None, :, None]
        fcor = 2.0 * OMEGA * sin_phi[None, None, None, :, None]
        return (u, v, w, t, pk, rho, inv_r, inv_rc, tan, fcor)

    def residual(du, dv, dw, dT, u_n, v_n, w_n, t_n, p_n):
        (u, v, w, t, pk, rho, inv_r, inv_rc, tan, fcor) = fields(u_n, v_n, w_n, t_n, p_n)
        (du_dt, dv_dt, dT_dt) = (du / HOUR, dv / HOUR, dT / HOUR)
        du_theta = grad_lon(u, dtheta)
        du_phi = grad_lat(u, dphi)
        du_z = grad_z(u, z_t)
        dv_theta = grad_lon(v, dtheta)
        dv_phi = grad_lat(v, dphi)
        dv_z = grad_z(v, z_t)
        dT_theta = grad_lon(t, dtheta)
        dT_phi = grad_lat(t, dphi)
        dT_z = grad_z(t, z_t)
        dp_theta = grad_lon(pk, dtheta)
        dp_phi = grad_lat(pk, dphi)
        fric = args.friction_coef * fric_mask
        fu = du_dt + u * inv_rc * du_theta + v * inv_r * du_phi + w * du_z - u * v * inv_r * tan - fcor * v + inv_rc * dp_theta / rho + fric * u
        fv = dv_dt + u * inv_rc * dv_theta + v * inv_r * dv_phi + w * dv_z + u * u * inv_r * tan + fcor * u + inv_r * dp_phi / rho + fric * v
        fT = dT_dt + u * inv_rc * dT_theta + v * inv_r * dT_phi + w * (dT_z + G / CP)
        return (fu, fv, fT)

    def load(h):
        u = torch.tensor(Uz[h][None, None])
        v = torch.tensor(Vz[h][None, None])
        w = torch.tensor(Wz[h][None, None])
        t = torch.tensor(Tz[h][None, None])
        p = torch.tensor(Pz[h][None, None])
        return (u, v, w, t, p)
    T_MIN_N = (T_MIN_K - mT_t) / sT_t
    T_MAX_N = (T_MAX_K - mT_t) / sT_t
    P_MIN_N = (math.log(PS_MIN_HPA) - mP) / sP
    P_MAX_N = (math.log(PS_MAX_HPA) - mP) / sP
    if args.resid_eval:
        model.load_state_dict(_ck['model'])
        model.eval()
        rs0 = T_tr
        hz = min(args.resid_horizon, H - rs0 - 1)
        pole = (cos_phi > COS_POLE_MIN).float()[None, None, None, :, None]
        den = float(pole.sum()) * nlon

        def _rms(f):
            return torch.sqrt((f ** 2 * pole).sum(dim=(0, 1, 3, 4)) / den).numpy()

        def _mab(f):
            return (f.abs() * pole).sum(dim=(0, 1, 3, 4)).numpy() / den
        rp = np.zeros((3, hz, L), np.float32)
        rt = np.zeros_like(rp)
        ap_ = np.zeros_like(rp)
        at = np.zeros_like(rp)
        rx = np.zeros_like(rp)
        su = np.zeros(hz, np.float32)
        sT = np.zeros(hz, np.float32)
        (u, v, w, t, p) = load(rs0)
        with torch.no_grad():
            for k in range(hz):
                (d3d, d2d) = forward_model(build_input(u, v, w, t, p, rs0 + k))
                (d3d, d2d) = smooth_incs(d3d, d2d, use_hv=args.inference_hypervisc)
                if args.mass_fix:
                    if args.mass_fix_cosphi:
                        d2d = d2d - (d2d * wcos2d).sum() / wcos2d.sum()
                    else:
                        d2d = d2d - d2d.mean()
                fs = residual(d3d[:, 0:1] * sU_t, d3d[:, 1:2] * sV_t, d3d[:, 2:3] * sW_t, d3d[:, 3:4] * sT_t, u, v, w, t, p)
                a = load(rs0 + k)
                b = load(rs0 + k + 1)
                ft = residual((b[0] - a[0]) * sU_t, (b[1] - a[1]) * sV_t, (b[2] - a[2]) * sW_t, (b[3] - a[3]) * sT_t, *a)
                (e3, e2) = forward_model(build_input(*a, rs0 + k))
                (e3, e2) = smooth_incs(e3, e2, use_hv=args.inference_hypervisc)
                fx = residual(e3[:, 0:1] * sU_t, e3[:, 1:2] * sV_t, e3[:, 2:3] * sW_t, e3[:, 3:4] * sT_t, *a)
                for i in range(3):
                    rp[i, k] = _rms(fs[i])
                    rt[i, k] = _rms(ft[i])
                    rx[i, k] = _rms(fx[i])
                    ap_[i, k] = _mab(fs[i])
                    at[i, k] = _mab(ft[i])
                u = u + d3d[:, 0:1]
                v = v + d3d[:, 1:2]
                w = w + d3d[:, 2:3]
                t = torch.clamp(t + d3d[:, 3:4], min=T_MIN_N, max=T_MAX_N)
                p = torch.clamp(p + d2d, min=P_MIN_N, max=P_MAX_N)
                su[k] = float(torch.sqrt((((u - b[0]) * sU_t)[0, 0, 0] ** 2).mean()))
                sT[k] = float(torch.sqrt((((t - b[3]) * sT_t)[0, 0, 0] ** 2).mean()))
        os.makedirs(args.outdir, exist_ok=True)
        np.savez_compressed(os.path.join(args.outdir, 'resid.npz'), z_km=(Z / 1000.0).astype(np.float32), rms_pred=rp, rms_truth=rt, rms_pred_on_truth=rx, mabs_pred=ap_, mabs_truth=at, surf_rmse_u=su, surf_rmse_T=sT, lambda_phys=np.float32(args.lambda_phys), epochs_per_stage=np.int32(args.epochs_per_stage), seed=np.int32(args.seed), names=np.array(['Ru [m/s2]', 'Rv [m/s2]', 'RT [K/s]']))
        for (i, nm) in enumerate(('Ru', 'Rv', 'RT')):
            print(f'[resid] {nm}: 予測/真値の RMS 比（全層・最初の 24 h 平均）= {float(rp[i, :24].mean() / rt[i, :24].mean()):.3f}、真値の状態では {float(rx[i, :24].mean() / rt[i, :24].mean()):.3f}')
        print(f'[resid] 地表 RMSE（t+{min(12, hz)} h）u: {su[min(11, hz - 1)]:.3f} m/s, T: {sT[min(11, hz - 1)]:.3f} K')
        print(f"[resid] saved {os.path.join(args.outdir, 'resid.npz')}")
        return
    rollouts = args.rollouts
    total_epochs = args.epochs_per_stage * len(rollouts)
    (ep_global, lr) = (resume_eg, args.lr * 0.7 ** resume_si)
    ema = [None] * 3
    ckpt_path = os.path.join(args.outdir, 'ckpt.pt')

    def phys_loss(fu, fv, fT, cw):
        fs = [fu, fv, fT]
        with torch.no_grad():
            for (i, f_) in enumerate(fs):
                s = f_.std().item() + 1e-09
                ema[i] = s if ema[i] is None else 0.99 * ema[i] + 0.01 * s
        pole = (cos_phi > COS_POLE_MIN).float()[None, None, None, :, None]
        tot = sum(((fs[i].abs() / ema[i] * pole * wlev_t).mean() for i in range(3)))
        return tot / 3.0 * cw
    print(f'[i] {L}層×{nlat}×{nlon} / 地表{Z[0] / 1000:.2f}km→圏界面{Z[-1] / 1000:.0f}km, λ_phys={args.lambda_phys}, terrain={args.use_terrain}, bc=({args.bc_lower},{args.bc_upper},w={args.w_bc}), w_spec={args.w_spec}, level_floor={args.level_weight_floor}, w_terr={args.w_terr}, w_wind_mass={args.w_wind_mass}, w_zonal={args.w_zonal}, w_spec_high={args.w_spec_high}, top_boost={args.top_boost}x{args.top_levels}lv')
    model.train()
    for (si, R) in enumerate(rollouts):
        if si < resume_si:
            continue
        for pg in opt.param_groups:
            pg['lr'] = lr
        lr *= 0.7
        starts = np.random.permutation(T_tr - R)
        for ep in range(args.epochs_per_stage):
            if si == resume_si and ep < resume_ep:
                continue
            eps = args.causal_eps * (1.0 - ep_global / max(total_epochs - 1, 1)) ** 2
            tot_d = tot_p = tot_b = tot_s = tot_m = tot_t = tot_wm = tot_sh = tot_zm = 0.0
            n = 0
            bad_batches = 0
            for s0 in starts[np.random.permutation(len(starts))[:max(6, 20 - si * 5)]]:
                s0 = int(s0)
                (u, v, w, t, p) = load(s0)
                loss = 0.0
                for k in range(R):
                    if args.noise > 0:
                        u_i = u + args.noise * torch.randn_like(u)
                        v_i = v + args.noise * torch.randn_like(v)
                        w_i = w + args.noise * torch.randn_like(w)
                        t_i = t + args.noise * torch.randn_like(t)
                        p_i = p + args.noise * torch.randn_like(p)
                    else:
                        (u_i, v_i, w_i, t_i, p_i) = (u, v, w, t, p)
                    (d3d, d2d) = forward_model(build_input(u_i, v_i, w_i, t_i, p_i, s0 + k))
                    (d3d, d2d) = smooth_incs(d3d, d2d)
                    if args.finetune_massfix and si == len(rollouts) - 1:
                        if args.mass_fix_cosphi:
                            d2d = d2d - (d2d * wcos2d_t).sum(dim=(2, 3), keepdim=True) / wcos2d_t.sum()
                        else:
                            d2d = d2d - d2d.mean()
                    du = d3d[:, 0:1] * sU_t
                    dv = d3d[:, 1:2] * sV_t
                    dw = d3d[:, 2:3] * sW_t
                    dT = d3d[:, 3:4] * sT_t
                    u_nxt = u + d3d[:, 0:1]
                    v_nxt = v + d3d[:, 1:2]
                    w_nxt = w + d3d[:, 2:3]
                    t_nxt = torch.clamp(t + d3d[:, 3:4], min=T_MIN_N, max=T_MAX_N)
                    p_nxt = torch.clamp(p + d2d, min=P_MIN_N, max=P_MAX_N)
                    (u_t, v_t, w_t, t_t, p_t) = load(s0 + k + 1)
                    loss_u = ((u_nxt - u_t) ** 2 * wlev_t * wu2_t).mean()
                    loss_v = ((v_nxt - v_t) ** 2 * wlev_t * wv2_t).mean()
                    loss_w = ((w_nxt - w_t) ** 2 * wlev_t * ww2_t).mean()
                    loss_T = ((t_nxt - t_t) ** 2 * wlev_t * wt2_t).mean()
                    loss_Ps = ((p_nxt - p_t) ** 2).mean() * wPs2
                    loss_d = args.u_weight * loss_u + args.v_weight * loss_v + args.w_weight * loss_w + args.T_weight * loss_T + args.Ps_weight * loss_Ps
                    loss = loss + loss_d
                    cw = math.exp(-eps * (T_tr - (s0 + k)))
                    if args.lambda_phys > 0:
                        (fu, fv, fT) = residual(du, dv, dw, dT, u, v, w, t, p)
                        lp = phys_loss(fu, fv, fT, cw)
                        loss = loss + args.lambda_phys * lp
                        tot_p += lp.item()
                    if args.w_bc > 0 and (args.bc_lower != 'none' or args.bc_upper != 'none'):
                        lb = bc_losses(u_nxt, v_nxt, w_nxt, dw_n=d3d[:, 2:3, 0], dwtop_n=d3d[:, 2:3, -1], t_n=t_nxt, p_n=p_nxt)
                        loss = loss + args.w_bc * lb * cw
                        tot_b += args.w_bc * lb.item()
                    if args.w_mass > 0:
                        lm = (p_nxt - p).mean() ** 2
                        loss = loss + args.w_mass * lm * cw
                        tot_m += args.w_mass * lm.item()
                    if args.w_terr > 0:
                        du0 = d3d[:, 0:1, 0]
                        dv0 = d3d[:, 1:2, 0]
                        lt = (gnorm * (du0 ** 2 + dv0 ** 2)).mean()
                        loss = loss + args.w_terr * lt * cw
                        tot_t += args.w_terr * lt.item()
                    if args.w_wind_mass > 0:
                        lwm = d3d[:, 0:1].mean() ** 2 + d3d[:, 1:2].mean() ** 2
                        loss = loss + args.w_wind_mass * lwm * cw
                        tot_wm += args.w_wind_mass * lwm.item()
                    if args.w_zonal > 0:
                        lzm = (d3d[:, 0:1].mean(dim=-1) ** 2).mean() + (d3d[:, 1:2].mean(dim=-1) ** 2).mean()
                        loss = loss + args.w_zonal * lzm * cw
                        tot_zm += args.w_zonal * lzm.item()
                    if args.w_spec_high > 0:
                        lsh = args.u_weight * spec3_hi(u_nxt, u_t) + args.v_weight * spec3_hi(v_nxt, v_t) + args.T_weight * spec3_hi(t_nxt, t_t) + args.Ps_weight * spec2_hi(p_nxt, p_t)
                        loss = loss + args.w_spec_high * lsh * cw
                        tot_sh += args.w_spec_high * lsh.item()
                    if args.w_spec > 0:
                        ls = args.u_weight * spec3(u_nxt, u_t) + args.v_weight * spec3(v_nxt, v_t) + args.T_weight * spec3(t_nxt, t_t) + args.Ps_weight * spec2(p_nxt, p_t)
                        loss = loss + args.w_spec * ls * cw
                        tot_s += args.w_spec * ls.item()
                    tot_d += loss_d.item()
                    n += 1
                    if not torch.isfinite(loss):
                        bad_batches += 1
                        break
                    if (k + 1) % args.bptt_steps == 0:
                        (u, v, w, t, p) = (u_nxt.detach(), v_nxt.detach(), w_nxt.detach(), t_nxt.detach(), p_nxt.detach())
                    else:
                        (u, v, w, t, p) = (u_nxt, v_nxt, w_nxt, t_nxt, p_nxt)
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if args.ema_decay > 0:
                    update_ema()
            ep_global += 1
            if args.save_every > 0 and ep_global % args.save_every == 0:
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'ema': ema_state, 'si': si, 'ep': ep + 1, 'ep_global': ep_global, 'args': vars(args)}, ckpt_path)
                print(f'    [ckpt saved @ep_global={ep_global}]')
            print(f'  [R={R:>2d}h] ep {ep + 1}/{args.epochs_per_stage} loss={tot_d / max(n, 1):.4e} phys={tot_p / max(n, 1):.3e} bc={tot_b / max(n, 1):.3e} spec={tot_s / max(n, 1):.3e} mass={tot_m / max(n, 1):.3e} terr={tot_t / max(n, 1):.3e} windm={tot_wm / max(n, 1):.3e} hispec={tot_sh / max(n, 1):.3e} zm={tot_zm / max(n, 1):.3e} bad={bad_batches}')
    rs = args.rollout_start if args.rollout_start is not None else T_tr
    print(f'[i] 評価: {rs}h→{H}h rollout (学習 {T_tr}h; terrain={args.use_terrain} bc={args.bc_lower}/{args.bc_upper} w_bc={args.w_bc} w_spec={args.w_spec} noise={args.noise} clip={args.clip_inc} hvisc={args.hypervisc} bptt={args.bptt_steps} ema={args.ema_decay})')
    if args.ema_decay > 0:
        backup = {k: v.clone() for (k, v) in model.state_dict().items()}
        model.load_state_dict(ema_state)
    model.eval()
    (u, v, w, t, p) = load(rs)
    horizon = H - rs - 1
    preds = []
    with torch.no_grad():
        for k in range(horizon):
            (d3d, d2d) = forward_model(build_input(u, v, w, t, p, rs + k))
            (d3d, d2d) = smooth_incs(d3d, d2d, use_hv=args.inference_hypervisc)
            if args.mass_fix:
                if args.mass_fix_cosphi:
                    d2d = d2d - (d2d * wcos2d).sum() / wcos2d.sum()
                else:
                    d2d = d2d - d2d.mean()
            u = u + d3d[:, 0:1]
            v = v + d3d[:, 1:2]
            w = w + d3d[:, 2:3]
            t = torch.clamp(t + d3d[:, 3:4], min=T_MIN_N, max=T_MAX_N)
            p = torch.clamp(p + d2d, min=P_MIN_N, max=P_MAX_N)
            preds.append((u.numpy(), v.numpy(), t.numpy(), p.numpy()))
    if args.ema_decay > 0:
        model.load_state_dict(backup)
    pu = np.stack([x[0][0, 0, 0] * sU0 + mU0 for x in preds])
    pv = np.stack([x[1][0, 0, 0] * sV0 + mV0 for x in preds])
    pt = np.stack([x[2][0, 0, 0] * sT0 + mT0 for x in preds])
    pp = np.stack([np.exp(x[3][0, 0] * sP + mP) for x in preds])
    (pu_raw, pv_raw, pt_raw) = (pu.copy(), pv.copy(), pt.copy())
    cal = None
    if args.calibrate and args.cal_hours > 0:
        cH = min(args.cal_hours, horizon)
        cal = {}
        for (nm, arr, tarr) in (('u', pu, U[rs + 1:rs + 1 + cH, 0]), ('v', pv, V[rs + 1:rs + 1 + cH, 0]), ('T', pt, T[rs + 1:rs + 1 + cH, 0])):
            mp = float(arr[:cH].mean())
            tp = float(tarr[:cH].mean())
            sp = float(arr[:cH].std() + 1e-12)
            st = float(tarr[:cH].std() + 1e-12)
            arr[:] = tp + (arr - mp) * (st / sp)
            cal[nm] = dict(factor=st / sp, truth_mean=tp, pred_mean=mp)
        print(f'[i] 分散キャリブレーション ({cH}h): ' + ', '.join((f"{k} x{v['factor']:.3f}" for (k, v) in cal.items())))
    print('\n===== 地表(k=0) rollout RMSE =====')
    (nans, metrics) = ([], {})
    for h in [11, 23, 47, 71, 95, 119, horizon - 1]:
        if h >= horizon:
            continue
        ru = float(np.sqrt(np.mean((pu[h] - U[rs + h + 1, 0]) ** 2)))
        rv = float(np.sqrt(np.mean((pv[h] - V[rs + h + 1, 0]) ** 2)))
        rt = float(np.sqrt(np.mean((pt[h] - T[rs + h + 1, 0]) ** 2)))
        rp = float(np.sqrt(np.mean((pp[h] - PS[rs + h + 1]) ** 2)))
        print(f'  t+{h + 1:>3d}h  u={ru:6.2f}  v={rv:6.2f}  T={rt:6.2f}  Ps={rp:6.2f}')
        metrics[f't+{h + 1}h'] = dict(u=ru, v=rv, T=rt, Ps=rp)
        nans.append(bool(np.isnan(ru) or np.isnan(rp)))
    print(f'[i] NaN発生: {any(nans)}')
    metrics_raw = {}
    for h in [11, 23, 47, 71, 95, 119, horizon - 1]:
        if h >= horizon:
            continue
        metrics_raw[f't+{h + 1}h'] = dict(u=float(np.sqrt(np.mean((pu_raw[h] - U[rs + h + 1, 0]) ** 2))), v=float(np.sqrt(np.mean((pv_raw[h] - V[rs + h + 1, 0]) ** 2))), T=float(np.sqrt(np.mean((pt_raw[h] - T[rs + h + 1, 0]) ** 2))), Ps=float(np.sqrt(np.mean((pp[h] - PS[rs + h + 1]) ** 2))))
    print('  [補正前] ' + '  '.join((f"t+{k[2:]}: u={d['u']:.2f} T={d['T']:.2f} Ps={d['Ps']:.2f}" for (k, d) in metrics_raw.items())))

    def acc2d(p_, t_):
        p0 = p_ - p_.mean()
        t0 = t_ - t_.mean()
        return float((p0 * t0).sum() / (np.sqrt((p0 * p0).sum() * (t0 * t0).sum()) + 1e-12))

    def spec_power(fx):
        h = np.hanning(fx.shape[-2]).astype(np.float32)[:, None]
        return np.abs(np.fft.rfft2(fx * h, norm='ortho')) ** 2

    def spec_ratio_bins(p_, t_, nb=8):
        (P_, T_) = (spec_power(p_), spec_power(t_))
        ky = np.fft.fftfreq(p_.shape[-2])[:, None] * p_.shape[-2]
        kx = np.fft.rfftfreq(p_.shape[-1]) * p_.shape[-1]
        kr = np.sqrt(ky ** 2 + kx ** 2)
        edges = np.logspace(0, np.log10(kr.max() + 1.0), nb + 1)
        return [float(P_[(kr >= edges[b]) & (kr < edges[b + 1])].mean() / (T_[(kr >= edges[b]) & (kr < edges[b + 1])].mean() + 1e-12)) for b in range(nb)]
    diag = {'acc': {}, 'spec_ratio': {}}
    print('\n===== 構造診断（地表: ACC / スペクトル比 低波数→高波数）=====')
    for h in [23, 47, 71, 95, 119, horizon - 1]:
        if h >= horizon:
            continue
        key = f't+{h + 1}h'
        accs = {'u': acc2d(pu[h], U[rs + h + 1, 0]), 'v': acc2d(pv[h], V[rs + h + 1, 0]), 'T': acc2d(pt[h], T[rs + h + 1, 0]), 'Ps': acc2d(pp[h], PS[rs + h + 1])}
        ratios = {'u': spec_ratio_bins(pu[h], U[rs + h + 1, 0]), 'v': spec_ratio_bins(pv[h], V[rs + h + 1, 0]), 'T': spec_ratio_bins(pt[h], T[rs + h + 1, 0]), 'Ps': spec_ratio_bins(pp[h], PS[rs + h + 1])}
        diag['acc'][key] = accs
        diag['spec_ratio'][key] = ratios
        print(f"  {key}: ACC u={accs['u']:.3f} v={accs['v']:.3f} T={accs['T']:.3f} Ps={accs['Ps']:.3f}")
    diag['acc_raw'] = {}
    for h in [23, 47, 71, 95, 119, horizon - 1]:
        if h >= horizon:
            continue
        diag['acc_raw'][f't+{h + 1}h'] = {'u': acc2d(pu_raw[h], U[rs + h + 1, 0]), 'v': acc2d(pv_raw[h], V[rs + h + 1, 0]), 'T': acc2d(pt_raw[h], T[rs + h + 1, 0]), 'Ps': acc2d(pp[h], PS[rs + h + 1])}
    print(f"  spec_ratio u@t+24h = {[round(r, 2) for r in diag['spec_ratio'].get('t+24h', {}).get('u', [])]}")
    torch.save(model.state_dict(), os.path.join(args.outdir, 'full3d.pt'))
    torch.save({'model': model.state_dict(), 'ema': ema_state, 'args': vars(args)}, os.path.join(args.outdir, 'final.pt'))
    with open(os.path.join(args.outdir, 'results.json'), 'w') as f:
        json.dump(dict(tag=args.tag, surface_rmse=metrics, surface_rmse_raw=metrics_raw, diagnostics=diag, calibration=cal, nan=bool(any(nans)), elapsed_sec=round(time.time() - t0, 1), config=vars(args)), f, indent=2)
    print(f'[i] 完了 ({time.time() - t0:.1f}s). results.json / final.pt を {args.outdir} に保存')
if __name__ == '__main__':
    main()
