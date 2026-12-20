"""Loads config.yaml and holds the few constants every other file shares."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Label mapping (same as the notebook): Fake = 0, Real = 1.
# The model's sigmoid output is the probability of REAL, called p_real.
FAKE, REAL = 0, 1
CLASS_NAMES = ["Fake", "Real"]


def load_config(path=None):
    """Read config.yaml and return it as a dict."""
    with open(path or ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fake_score(p_real):
    """The 'fake side' score used everywhere: fake_score = 1 - p_real.
    High fake_score means the model thinks the image is fake."""
    return 1.0 - p_real


def path(cfg, key):
    """Absolute path of a folder named in config.yaml -> paths."""
    return ROOT / cfg["paths"][key]
