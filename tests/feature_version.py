"""Shared cells that switch a notebook between feature set v1 (notebook 06) and v2 (notebook 20).

Used by build_nb15.py and build_nb17.py: one place, so every notebook builds v2 the same way.
"""

SETTING = 'FEATURE_VERSION = "v1"    # "v1" = the 38 features of notebook 06 (default: no RR variant beat it on held-out DS2 when chosen on DS1, notebook 20); "v2" = RR / patient mean RR\n'

MD = r"""
## 2b. Feature version

* `v1` (default): the 38 features of notebook 06. Notebook 20 chose a feature set on DS1 only; on held-out DS2 none beat `v1`.
* `v2`: the RR variant of notebook 20. The 3 absolute RR features (seconds) are dropped and 4 RR features divided by the patient's own **mean** RR (trailing 5 min, causal) are added: 39 features. Code: `src/rr_norm.py`.
  `v2` lifts DS2 S-F1 to 0.58, almost all from record 232, so treat it as an analysis, not as the baseline.
"""

CODE = r"""
assert FEATURE_VERSION in {"v1", "v2"}
FEATURE_COLUMNS_V1 = list(FEATURE_COLUMNS)
if FEATURE_VERSION == "v2":
    try:
        from src import rr_norm          # only v2 needs the repo's src/ folder
    except ImportError as e:
        raise ImportError("FEATURE_VERSION = 'v2' needs the repo's src/ folder. Run this notebook from inside the repo clone, "
                          "or copy src/ next to it.") from e
    X_features = rr_norm.to_v2(X_features, metadata, fs=360)
    FEATURE_COLUMNS = list(X_features.columns)
    assert FEATURE_COLUMNS == rr_norm.v2_columns(FEATURE_COLUMNS_V1)
    X_ALL = X_features.to_numpy(dtype=np.float32)
RR_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("rr_")]
MORPH_COLUMNS = [c for c in FEATURE_COLUMNS if not c.startswith("rr_")]
assert X_ALL.shape == (len(Y), len(FEATURE_COLUMNS)) and len(MORPH_COLUMNS) == 33
print(f"Feature version {FEATURE_VERSION}: {len(FEATURE_COLUMNS)} features ({len(MORPH_COLUMNS)} morphology + RR: {RR_COLUMNS})")
"""

# Absolute RR columns that get a patient-relative copy (x / patient median). v2 has none: its RR features are already relative.
REL_RATIO_EXPR = '[c for c in ["rr_previous", "rr_next", "rr_median_previous_10"] if c in FEATURE_COLUMNS]'


def add_cells(md, code):
    md(MD)
    code(CODE)


def fill(src):
    """Replace the placeholders used in the builders' code cells."""
    return src.replace("@@FV_SETTING@@\n", SETTING).replace("@@FV_REL_RATIO@@", REL_RATIO_EXPR)
