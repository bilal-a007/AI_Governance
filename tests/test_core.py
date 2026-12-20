"""Small tests. They need no dataset and run on CPU: random tensors and temp files only."""
import csv
import numpy as np
import pytest
import torch

from src import risk
from src.config import CLASS_NAMES, FAKE, REAL, fake_score
from src.evaluate import compute_metrics, roc_auc
from src.logging_utils import log_override, log_prediction
from src.model import EXPECTED_CNN_PARAMS, DeepfakeCNN, count_params
from src.thresholds import LIKELY_FAKE, LIKELY_REAL, REVIEW, assign_zone, choose_thresholds


def test_label_mapping_and_fake_score():
    assert (FAKE, REAL) == (0, 1) and CLASS_NAMES == ["Fake", "Real"]
    assert fake_score(0.25) == 0.75


def test_model_shape_and_params():
    m = DeepfakeCNN(128).eval()
    assert m(torch.randn(2, 3, 128, 128)).shape == (2, 1)
    assert count_params(m) == EXPECTED_CNN_PARAMS == 9_629_089


def test_risk_score_and_bands():
    assert risk.score(3, 4) == 12
    for s, b in [(4, "Low"), (5, "Medium"), (9, "Medium"), (10, "High"), (15, "High"), (16, "Critical"), (25, "Critical")]:
        assert risk.band(s) == b
    with pytest.raises(ValueError):
        risk.score(0, 3)
    assert [risk.likelihood_from_rate(r) for r in (0.005, 0.01, 0.05, 0.15, 0.3)] == [1, 2, 3, 4, 5]


def test_zone_boundaries():
    assert assign_zone(0.9, 0.1, 0.9) == LIKELY_FAKE      # equal to t_high -> fake
    assert assign_zone(0.1, 0.1, 0.9) == LIKELY_REAL      # equal to t_low -> real
    assert assign_zone(0.5, 0.1, 0.9) == REVIEW


def test_thresholds_meet_target_and_order():
    rng = np.random.default_rng(0)
    fakes, reals = rng.beta(5, 2, 2000), rng.beta(2, 5, 2000)    # fake scores high, real scores low
    lo, hi = choose_thresholds(fakes, reals, 5)
    assert lo <= hi
    assert (fakes <= lo).mean() <= 0.05 and (reals >= hi).mean() <= 0.05


def test_metrics_hand_computed():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_real = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.6, 0.4])   # one fake called real, one real called fake
    m = compute_metrics(labels, p_real)
    assert m["confusion_matrix"] == [[3, 1], [1, 3]]
    assert m["accuracy"] == 0.75 and m["fake"]["recall"] == 0.75 and m["fake_false_negative_rate"] == 0.25
    assert roc_auc(labels, 1 - p_real) == pytest.approx(0.75)  # 12 of 16 fake-real pairs ranked correctly


def test_logger_writes_hash_not_image(tmp_path):
    img = b"\x89PNG-fake-image-bytes-0123456789"
    f = tmp_path / "p.csv"
    h = log_prediction(f, img, 0.42, REVIEW, "m", "v1")
    text = f.read_text()
    assert h in text and "fake-image-bytes" not in text and len(h) == 64
    o = tmp_path / "o.csv"
    log_override(o, h, REVIEW, "Real", "looks like a normal photo")
    assert list(csv.DictReader(open(o)))[0]["image_sha256"] == h
    with pytest.raises(ValueError):
        log_override(o, h, REVIEW, "Real", "  ")


def test_traceability_files_exist():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("u", root / "scripts" / "update_traceability_status.py")
    u = importlib.util.module_from_spec(spec); spec.loader.exec_module(u)
    rows = list(csv.DictReader(open(u.MATRIX, encoding="utf-8")))
    assert len(rows) >= 14
    # files produced by running the pipeline (reports/) may be absent on a fresh clone; code/docs must exist
    for r in rows:
        for f in (x.strip() for x in (r["artifact_path"]).split(";") if x.strip()):
            assert (root / f).exists() or f.startswith("reports/") or f.startswith("logs/"), (r["nist_id"], f)
