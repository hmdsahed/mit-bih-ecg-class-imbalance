"""Shared cells that switch a notebook between feature set v1 (notebook 06) and v2 (notebook 20).

Used by build_nb15.py and build_nb17.py: one place, so every notebook builds v2 the same way.
"""

SETTING = 'FEATURE_VERSION = "v2"    # "v2" = stronger no-label baseline (notebook 20); "v1" = the 38 features of notebook 06 (old baseline, for comparison)\n'

MD = r"""
## 2b. Feature version

* `v2` (default): the stronger no-label baseline of notebook 20. The 3 absolute RR features (seconds) are dropped and 4 RR features divided by the patient's own **mean** RR (trailing 5 min, causal) are added: 39 features. Code: `src/rr_norm.py`.
* `v1`: the 38 features of notebook 06. Use it to reproduce the old-baseline numbers.
"""

CODE = r"""
assert FEATURE_VERSION in {"v1", "v2"}
from src import rr_norm
FEATURE_COLUMNS_V1 = list(FEATURE_COLUMNS)
if FEATURE_VERSION == "v2":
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
