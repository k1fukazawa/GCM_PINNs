# GCM output used for training and validation (metadata)

The GCM output is not part of this repository. It is published at the data archive of
the Research Institute for Humanity and Nature (RIHN-DAS):

https://www.chikyu.ac.jp/RIHNDAS/Open_data/GCM_PINNs/

The six files of that directory form the input directory of `code/` (`--dir`; README,
Section 3). A machine-readable copy of this description is given in `data_metadata.json`.

## Summary

| item | content |
|---|---|
| Title | Hourly output of a general circulation model from the ground surface to the exobase for January 2020 (training and validation data of GCM_PINNs) |
| Creators | Yasunobu Miyoshi (Kyushu University): GCM and integration; Keiichiro Fukazawa (Research Institute for Humanity and Nature): conversion and archiving |
| Model | Neutral-atmosphere GCM corresponding to the neutral part of GAIA (Miyoshi 1999; Miyoshi and Fujiwara 2003; Jin et al. 2011) |
| Resolution | T42 (128 longitudes x 64 latitudes), 150 levels from the lowest level above the ground to the exobase |
| Period | 31 days from 00:00 UT on 1 January 2020; 744 records at 1-h intervals (1-h means) |
| Conditions | F10.7 = 70; geomagnetic activity and ionosphere held constant; no nudging during the 31 days. The initial state was taken from a continuous integration started in 2010, in which the lower atmosphere was nudged toward meteorological reanalysis data. |
| Format | NumPy binary (`.npy`), one `float32` array per file; six files, 18.3 GB in total |
| Licence | CC BY 4.0 |
| Related publication | Fukazawa, K., Miyoshi, Y. Effects of normalization, loss terms, and a physics loss on a neural network surrogate model of a general circulation model. Submitted to Earth, Planets and Space. |

## Files

| file | shape | variable | unit | size [bytes] |
|---|---|---|---|---|
| `gu.npy` | `[744, 150, 64, 128]` | zonal wind | m/s | 3,656,908,928 |
| `gv.npy` | `[744, 150, 64, 128]` | meridional wind | m/s | 3,656,908,928 |
| `gw.npy` | `[744, 150, 64, 128]` | pressure vertical velocity (omega) | hPa/s | 3,656,908,928 |
| `gt.npy` | `[744, 150, 64, 128]` | temperature | K | 3,656,908,928 |
| `gp.npy` | `[744, 64, 128]` | surface pressure | hPa | 24,379,520 |
| `multilayer_gz.npy` | `[744, 150, 64, 128]` | geopotential height of each level | m | 3,656,908,928 |

All arrays are 32-bit floating point (`float32`). The total size is 18,308,924,160 bytes
(18.3 GB).

Each file is at `https://www.chikyu.ac.jp/RIHNDAS/Open_data/GCM_PINNs/<file>`.

## Axes and conventions

* Time: index 0 corresponds to 00:00 UT on 1 January 2020; the interval is 1 h, and each
  record is a 1-h mean.
* Level: index 0 is the lowest level. The vertical coordinate is sigma between the surface
  pressure and 220 hPa for the lowest 19 layers and pressure above; the half-level
  pressures are listed in `code/train.py` (`PSIGML_HPA`).
* Latitude: index 0 is the northernmost row (north to south).
* Longitude: eastward from index 0, which is taken as 0 deg E in `code/`.
* `gw.npy` is the pressure vertical velocity, not a geometric vertical velocity. It is zero
  at the lowest level at all grid points.
* The surface height used as an input channel is the geopotential height of the lowest
  level at the first record (`multilayer_gz.npy[0, 0]`).

## Use in the paper

The first 600 records (25 days) were used for training and the following 144 for
validation. Of the 150 levels, 48 were extracted at nearly equal intervals in level index
(`code/train.py`, `--levels 48`).

## Download

```bash
BASE=https://www.chikyu.ac.jp/RIHNDAS/Open_data/GCM_PINNs
mkdir -p npy && cd npy
for f in gu gv gw gt gp multilayer_gz; do wget $BASE/$f.npy; done
```

## Citation

Please cite the related publication and this repository (README, Section 9) when the data
are used.
