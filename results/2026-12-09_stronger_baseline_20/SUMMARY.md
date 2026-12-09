# Notebook 20: stronger no-label baseline (full)

Config `dc95dd5ec0`. Model M3_XGB, notebook 06 pipeline. Set chosen on DS1 only: `v2_median`.

| protocol | set | macro-F1 | S Se | S +P | S-F1 | V-F1 | F-F1 | S-F1 without 232 |
|---|---|---|---|---|---|---|---|---|
| DS1_LOSO | v1 | 0.477 | 0.329 | 0.140 | 0.196 | 0.734 | 0.017 | 0.196 |
| DS1_LOSO | v1_noabs | 0.471 | 0.264 | 0.114 | 0.159 | 0.733 | 0.048 | 0.159 |
| DS1_LOSO | v2_median | 0.486 | 0.317 | 0.146 | 0.200 | 0.740 | 0.050 | 0.200 |
| DS1_LOSO | v2 | 0.484 | 0.249 | 0.125 | 0.167 | 0.760 | 0.056 | 0.167 |
| DS2 | v1 | 0.518 | 0.193 | 0.211 | 0.201 | 0.926 | 0.000 | 0.294 |
| DS2 | v1_noabs | 0.487 | 0.234 | 0.116 | 0.155 | 0.912 | 0.000 | 0.154 |
| DS2 | v2_median | 0.505 | 0.200 | 0.170 | 0.184 | 0.927 | 0.000 | 0.247 |
| DS2 | v2 | 0.608 | 0.912 | 0.427 | 0.582 | 0.927 | 0.001 | 0.210 |
| DS2 | v2_global | 0.620 | 0.922 | 0.482 | 0.633 | 0.924 | 0.000 | 0.250 |
| LOSO | v1 | 0.506 | 0.327 | 0.173 | 0.226 | 0.853 | 0.016 | 0.249 |
| LOSO | v2_median | 0.513 | 0.390 | 0.220 | 0.281 | 0.850 | 0.005 | 0.273 |
| LOSO | v2 | 0.570 | 0.784 | 0.360 | 0.493 | 0.857 | 0.007 | 0.276 |

**Chosen on DS1 only (LOSO over 22 DS1 subjects): `v2_median`.** DS1 macro-F1: v1 0.477, v1_noabs 0.471, v2_median 0.486, v2 0.484. Its DS2 row above is the held-out test.

Paired Δ vs v1 (bootstrap over patients, 95% CI):
* DS1_LOSO `v2_median`: macro-F1 +0.009 [-0.025, +0.041], S-F1 +0.004 [-0.070, +0.062]
* DS2 `v2_median`: macro-F1 -0.013 [-0.037, +0.000], S-F1 -0.018 [-0.110, +0.012]
* LOSO `v2_median`: macro-F1 +0.007 [-0.023, +0.031], S-F1 +0.055 [-0.028, +0.121]

v1 reproduces notebook 06: max |T diff| 0.0267, max |τ diff| 0.040.
