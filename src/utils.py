"""Device, seeding and results-folder helpers."""
import json
import os
import random
from datetime import date

import numpy as np

from .config import RESULTS_DIR


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def get_device():
    """cuda (Colab GPU) > mps (Apple M-series) > cpu. Returns a torch.device."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def new_run_dir(experiment: str, config: dict | None = None, day: str | None = None):
    """Create results/<date>_<experiment>/ (+figures/) and save config.json."""
    day = day or date.today().isoformat()
    run = RESULTS_DIR / f"{day}_{experiment}"
    (run / "figures").mkdir(parents=True, exist_ok=True)
    if config is not None:
        with open(run / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)
    return run
