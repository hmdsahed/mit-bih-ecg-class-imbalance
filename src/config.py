"""Paths and dataset constants. Edit here, not in notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set ECG_DATA_DIR to keep data elsewhere (e.g. Google Drive on Colab)
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw" / "mitdb"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"

FS = 360                 # MIT-BIH sampling rate (Hz)
WIN_BEFORE = 90          # samples before R peak
WIN_AFTER = 90           # samples after R peak  -> 180-sample window
LEAD = "MLII"

ALL_RECORDS = [
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115,
    116, 117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208,
    209, 210, 212, 213, 214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231,
    232, 233, 234,
]
PACED_RECORDS = [102, 104, 107, 217]     # excluded (AAMI practice)
RECORDS = [r for r in ALL_RECORDS if r not in PACED_RECORDS]   # 44 records

# 201 and 202 are the same person -> one subject (43 subjects)
SUBJECT_OF = {r: (201 if r == 202 else r) for r in RECORDS}

# de Chazal et al. (2004) inter-patient split
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203,
       205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214,
       219, 221, 222, 228, 231, 232, 233, 234]

# AAMI mapping (4 classes, Q excluded as a target)
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}
CLASSES = ["N", "S", "V", "F"]
# Beats used as RR anchors (AAMI beats + Q-class beats)
RR_ANCHOR_SYMBOLS = set(AAMI) | {"/", "f", "Q"}
