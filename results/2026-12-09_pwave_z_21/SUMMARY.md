# Notebook 21: P-wave features and per-patient standardization (full)

Config `ae1c111941`. Model M3_XGB, notebook 06 pipeline. Set chosen on DS1 only: `v1_z`.

| protocol | set | macro-F1 | S Se | S +P | S-F1 | V-F1 | F-F1 | S-F1 without 232 |
|---|---|---|---|---|---|---|---|---|
| DS1_LOSO | v1 | 0.477 | 0.329 | 0.140 | 0.196 | 0.734 | 0.017 | 0.196 |
| DS1_LOSO | v1_P | 0.481 | 0.283 | 0.130 | 0.178 | 0.737 | 0.048 | 0.178 |
| DS1_LOSO | v1_z | 0.500 | 0.415 | 0.390 | 0.402 | 0.638 | 0.000 | 0.402 |
| DS1_LOSO | v1_P_z | 0.493 | 0.406 | 0.374 | 0.389 | 0.621 | 0.000 | 0.389 |
| DS2 | v1 | 0.518 | 0.193 | 0.211 | 0.201 | 0.926 | 0.000 | 0.294 |
| DS2 | v1_P | 0.523 | 0.185 | 0.222 | 0.201 | 0.930 | 0.002 | 0.310 |
| DS2 | v1_z | 0.478 | 0.138 | 0.177 | 0.155 | 0.677 | 0.140 | 0.268 |
| DS2 | v1_P_z | 0.480 | 0.097 | 0.170 | 0.124 | 0.672 | 0.183 | 0.237 |
| LOSO | v1 | 0.506 | 0.327 | 0.173 | 0.226 | 0.853 | 0.016 | 0.249 |
| LOSO | v1_z | 0.507 | 0.300 | 0.188 | 0.231 | 0.760 | 0.082 | 0.286 |

**Chosen on DS1 only (LOSO over 22 DS1 subjects): `v1_z`.** DS1 macro-F1: v1 0.477, v1_P 0.481, v1_z 0.500, v1_P_z 0.493. Its DS2 row above is the held-out test.

Paired Δ vs v1 (bootstrap over patients, 95% CI):
* DS1_LOSO `v1_z`: macro-F1 +0.024 [-0.060, +0.101], S-F1 +0.206 [+0.005, +0.426]
* DS2 `v1_z`: macro-F1 -0.040 [-0.135, +0.030], S-F1 -0.046 [-0.180, +0.194]
* LOSO `v1_z`: macro-F1 +0.001 [-0.046, +0.051], S-F1 +0.005 [-0.087, +0.137]

v1 reproduces notebook 06: max |T diff| 0.0267, max |τ diff| 0.040.
