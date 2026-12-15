# Methodology figures

`python paper/method_figures/make_method_figures.py` writes to `paper/latex/figures/`:

* **FigM1_pipeline_protocol** (.pdf vector, .png 300 dpi): (a) MIT-BIH, AAMI exclusion, DS1/DS2 inter-patient split, real MLII snippets (records 100, 232), share of DS2 S beats in record 232; (b) global vs causal RR normalisation on the real RR series of record 232; (c) literature vs strict evaluation protocols.
* **FigM2_model_architecture**: the notebook 23 CNN + RR model (stem + 4 residual blocks, GAP, RR MLP, concat, head) in 3D-block style, with a zoomed inset on the 5 log RR ratios and the global vs causal patient average.

Records 100 and 232 are read from `data/raw/mitdb` (fetched from the PhysioNet open-data mirror if missing) and filtered with `src.data.load_record`. Layer sizes match `BeatNet` in `tests/build_nb23.py` (length 250 → 125 → 125 → 63 → 63 → 32; channels 32/32/64/64/128).
