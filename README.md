# MIT-BIH ECG: class imbalance in subject-independent heartbeat classification

Why do models that score ~92% accuracy on MIT-BIH still miss most S and F beats in **unseen patients**? This repo holds the code, notebooks and results for that question.

Preprint: *The Accuracy Paradox in Medical AI: Evidence from Subject-Independent ECG Arrhythmia Classification* (Preprints.org, 2026). doi: [10.20944/preprints202611.2459.v1](https://doi.org/10.20944/preprints202611.2459.v1)

**Latest manuscript (IOP template, 19 Dec 2026):** [paper/iop/main.pdf](paper/iop/main.pdf) (LaTeX source: [paper/iop/main.tex](paper/iop/main.tex)). `paper/latex/manuscript_v2.pdf` is the older version.

## Setup

**Mac (M1/M2/M3):**
```bash
git clone https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git
cd mit-bih-ecg-class-imbalance
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

**Colab:** open a notebook from GitHub (File → Open notebook → GitHub tab, paste the repo URL). The first cell clones the repo and installs what's missing. Data goes to Google Drive so you only download it once.

GPU: `src.utils.get_device()` picks `cuda` (Colab) → `mps` (Mac) → `cpu`.

## Layout

```
data/         raw + processed data (not in git, see data/README.md)
notebooks/    numbered, run in order (05 → 21); 20–21 = label-free feature tests (v1 stays the baseline)
              archive/ holds early exploration (01–04) and dead ends (07 headroom, 12 weighting ablation)
src/          shared code, imported by notebooks
  config.py     paths, record lists, DS1/DS2, AAMI mapping
  data.py       download, filter, segment, RR features
  features.py   38 features per beat (feature set v1, notebook 06)
  rr_norm.py    feature set v2: drop absolute RR, add RR / patient mean RR (notebook 20)
  rr_context.py causal RR median / irregularity / Saenz-style features (notebook 26)
  paired_tests.py per-record counts + paired tests of notebook 25, reusable (notebook 26)
  splits.py     de Chazal DS1/DS2, LOSO (43 subjects), inner subject split
  metrics.py    macro F1, per-class P/R/F1, AP, subject bootstrap CI
  seed_study.py many training seeds of the Zhang-style CNN and our CNN, resumable (notebook 33)
  svdb.py, svdb_seeds.py SVDB conversion; the seeds of notebook 33 on SVDB (notebook 34)
  saenz_seeds.py Saenz-Cogollo forests with other random seeds (notebook 35)
  rr_rule.py    simplest S-beat baseline: early beats by RR ratio, threshold from DS1 (notebook 37)
  ds1_oof.py    out-of-fold DS1 probabilities of the strict models, to choose S thresholds on DS1 (notebook 41)
  alforja_reference.py  why Alforja and Aban 2026 misses record 232: feature swaps and RR reference (notebook 41)
  next_rr.py    all five strict methods with and without the next RR interval (notebook 42)
  incart_four_classes.py  four-class INCART counts of the 20 Zhang-style and Saenz-Cogollo models (notebook 43)
  crossed_tests.py tests over records and seeds together (notebook 33)
  strict_models.py the four strict models, ready to test on any database (notebook 31)
  utils.py      device, seeds, results folder
  repro/        re-implementations of published DS1→DS2 methods (notebook 24): de Chazal 2004,
                Mondéjar-Guerra 2019, Saenz-Cogollo 2020, Zhang 2021
results/      one folder per run: <date>_<experiment>/
docs/         EXPERIMENT_LOG.md, citation notes, LIT_COMPARISON_DS2.md (checked published DS2 numbers)
```

## Rules we follow

1. **Split by subject, never by beat.** 201 and 202 are one subject.
2. **Fit anything (scaler, imputer, threshold, SMOTE) on training subjects only.**
3. **Report macro F1 and per-class F1**, not just accuracy.
4. Every run gets a `results/` folder and a line in `docs/EXPERIMENT_LOG.md`.

## Data

MIT-BIH Arrhythmia Database, PhysioNet. See [data/README.md](data/README.md).
