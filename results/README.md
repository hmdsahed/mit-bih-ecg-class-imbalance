# Results

One folder per run: `results/<YYYY-MM-DD>_<experiment>/`

Each holds:
- `config.json` (every setting needed to rerun it)
- `metrics.csv` (per fold / seed / class)
- `figures/`

Create one with `src.utils.new_run_dir("loso_xgb_baseline", config)`.
Then add one line to `docs/EXPERIMENT_LOG.md`.
