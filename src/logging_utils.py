"""Prediction and human-override logging for the demo app.
Privacy rule: we store only a SHA-256 hash of the image bytes, NEVER the image itself.
# NIST MANAGE 4.1 (post-deployment monitoring, override and feedback), GOVERN 3.2 (human-AI roles)
"""
import csv
import hashlib
from datetime import datetime
from pathlib import Path

PRED_COLS = ["timestamp", "image_sha256", "fake_score", "zone", "model_version", "policy_version"]
OVERRIDE_COLS = ["timestamp", "image_sha256", "model_zone", "human_decision", "reason"]


def image_hash(image_bytes):
    """SHA-256 of the raw file bytes (the only trace of the image we keep)."""
    return hashlib.sha256(image_bytes).hexdigest()


def _append(file, cols, row):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(cols)
        w.writerow(row)


def log_prediction(file, image_bytes, fake_score, zone, model_version, policy_version):
    """Append one prediction row. Returns the image hash (used to link overrides)."""
    h = image_hash(image_bytes)
    _append(file, PRED_COLS, [datetime.now().isoformat(timespec="seconds"), h,
                              f"{fake_score:.6f}", zone, model_version, policy_version])
    return h


def log_override(file, img_hash, model_zone, human_decision, reason):
    """Append one human-reviewer decision (Real/Fake) with a mandatory short reason."""
    if human_decision not in ("Real", "Fake"):
        raise ValueError("human_decision must be 'Real' or 'Fake'")
    if not reason or not reason.strip():
        raise ValueError("a reason is required (reduces automation bias)")
    _append(file, OVERRIDE_COLS, [datetime.now().isoformat(timespec="seconds"), img_hash,
                                  model_zone, human_decision, reason.strip()])
