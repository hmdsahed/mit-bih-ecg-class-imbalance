# Data

Raw data is **not** in git. Get it once:

**Option A (automatic):** run `notebooks/01_preprocess.ipynb`. It downloads MIT-BIH into `data/raw/mitdb/`.

**Option B (manual):**
```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/mitdb https://physionet.org/files/mitdb/1.0.0/
```

Source: MIT-BIH Arrhythmia Database v1.0.0, PhysioNet. https://doi.org/10.13026/C2F305

Cite both:
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol. 2001;20(3):45-50.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation. 2000;101(23):e215-e220.

## Layout after preprocessing

```
data/
  raw/mitdb/        48 records (.hea .dat .atr), ~100 MB
  processed/
    beats.parquet   one row per beat: record, subject, sample, symbol, label, 38 features
    segments.npy    raw 180-sample beat windows (float32), same row order
```
