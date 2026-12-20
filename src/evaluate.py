"""Evaluation: accuracy, per-class metrics, confusion matrix, ROC/AUC, calibration.
Run:  python -m src.evaluate --model cnn

SIGN CONVENTION (read once, used everywhere):
  labels: Fake = 0, Real = 1.  The model outputs p_real = P(image is Real).
  fake_score = 1 - p_real.  "Positive class" for ROC / alarms = FAKE, scored by fake_score.
  Default decision (as in the report): predict Real if p_real >= 0.5.

# NIST MEASURE 1.1: metric choice. The key risk is a FAKE passed as REAL, so the metric
#   we care most about is FAKE RECALL (= 1 - fake false-negative rate). Plain accuracy can
#   hide it, so we always report both, plus threshold-free ROC AUC.
# NIST MEASURE 2.1 / 2.5: test sets, metrics and tools are documented in the model card;
#   validity (AUC, calibration) and limits are reported here.
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from src.config import CLASS_NAMES, FAKE, REAL, ROOT, fake_score, load_config, path
from src.data import build_transforms, make_dataset, make_loader
from src.model import build_model


# ---------------------------------------------------------------- prediction
def predict_loader(model, loader, device):
    """Run the model on a loader. Returns (p_real array, true labels array)."""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            out = model(images.to(device)).squeeze(1).cpu().numpy()
            probs.append(np.atleast_1d(out)); labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


# ------------------------------------------------------------------- metrics
def roc_curve_fake(labels, fscore):
    """ROC points with FAKE as the positive class, scored by fake_score."""
    pos = (labels == FAKE).astype(int)
    order = np.argsort(-fscore, kind="mergesort")
    s, y = fscore[order], pos[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]       # last index of each distinct score
    tpr = np.r_[0, tps[last] / tps[-1]]
    fpr = np.r_[0, fps[last] / fps[-1]]
    return fpr, tpr


def roc_auc(labels, fscore):
    """Area under the ROC curve (fake = positive)."""
    fpr, tpr = roc_curve_fake(labels, fscore)
    return float(np.trapezoid(tpr, fpr))


def expected_calibration_error(labels, p_real, bins=10):
    """ECE: average gap between confidence and accuracy, over equal-width confidence bins."""
    pred = (p_real >= 0.5).astype(int)
    conf = np.maximum(p_real, 1 - p_real)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return float(ece), rows


def compute_metrics(labels, p_real):
    """All headline numbers at threshold 0.5 on p_real, plus AUC and ECE."""
    pred = (p_real >= 0.5).astype(int)
    cm = np.zeros((2, 2), dtype=int)                  # rows = true [Fake, Real], cols = predicted
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    out = {"n": int(len(labels)), "n_fake": int(cm[FAKE].sum()), "n_real": int(cm[REAL].sum()),
           "threshold_on_p_real": 0.5, "confusion_matrix": cm.tolist(),
           "accuracy": float((cm[0, 0] + cm[1, 1]) / cm.sum())}
    f1s, supports = [], []
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c].sum() if cm[c].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name.lower()] = {"precision": float(prec), "recall": float(rec), "f1": float(f1),
                             "support": int(cm[c].sum())}
        f1s.append(f1); supports.append(cm[c].sum())
    out["macro_f1"] = float(np.mean(f1s))
    out["weighted_f1"] = float(np.average(f1s, weights=supports))
    out["fake_false_negative_rate"] = float(cm[FAKE, REAL] / cm[FAKE].sum())   # fakes called real
    out["real_false_positive_rate"] = float(cm[REAL, FAKE] / cm[REAL].sum())   # reals called fake
    out["roc_auc"] = roc_auc(labels, fake_score(p_real))
    out["ece"] = expected_calibration_error(labels, p_real)[0]
    return out


# --------------------------------------------------------------------- plots
def save_plots(labels, p_real, tag, reports):
    """Confusion matrix, ROC curve and reliability diagram as PNGs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = compute_metrics(labels, p_real)
    cm = np.array(m["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES); ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - {tag}")
    fig.tight_layout(); fig.savefig(reports / f"confusion_matrix_{tag}.png", dpi=150); plt.close(fig)

    fpr, tpr = roc_curve_fake(labels, fake_score(p_real))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {m['roc_auc']:.4f}"); ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate (reals flagged fake)"); ax.set_ylabel("True positive rate (fakes caught)")
    ax.set_title(f"ROC curve (fake = positive) - {tag}"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(reports / f"roc_curve_{tag}.png", dpi=150); plt.close(fig)

    _, rows = expected_calibration_error(labels, p_real)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0.5, 1], [0.5, 1], "k--", alpha=0.4, label="perfect")
    ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=f"model (ECE = {m['ece']:.3f})")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_title(f"Reliability - {tag}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(reports / f"calibration_{tag}.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ the job
def load_trained(model_name, weights, cfg, device):
    """Build the model and load saved weights."""
    model = build_model(model_name, cfg["img_size"], pretrained=False).to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports = path(cfg, "reports_dir")
    reports.mkdir(exist_ok=True)
    weights = args.weights or (ROOT / cfg["weights_file"] if args.model == "cnn"
                               else path(cfg, "models_dir") / "best_resnet18.pth")
    model = load_trained(args.model, weights, cfg, device)
    _, eval_tf = build_transforms(cfg["img_size"])
    prefix = "" if args.model == "cnn" else "resnet18_"

    result = {}
    for split, tag in (("Validation", "val"), ("Test", "test")):
        ds = make_dataset(cfg, split, eval_tf)
        p_real, labels = predict_loader(model, make_loader(ds, cfg), device)
        # loader is not shuffled, so row i of the predictions = ds.samples[i]
        pd.DataFrame({"path": [Path_rel(p) for p, _ in ds.samples],
                      "true_label": [CLASS_NAMES[y] for _, y in ds.samples],
                      "p_real": p_real, "fake_score": fake_score(p_real)}
                     ).to_csv(reports / f"{prefix}{tag}_predictions.csv", index=False)
        result[tag] = compute_metrics(labels, p_real)
        result[tag]["class_counts"] = ds.class_counts()
        save_plots(labels, p_real, f"{prefix}{tag}", reports)
        r = result[tag]
        print(f"[{args.model}/{tag}] acc {r['accuracy']:.4f} fake recall {r['fake']['recall']:.4f} "
              f"real recall {r['real']['recall']:.4f} AUC {r['roc_auc']:.4f}")

    # merge into metrics.json (one entry per model)
    mpath = reports / "metrics.json"
    allm = json.loads(mpath.read_text()) if mpath.exists() else {}
    allm[args.model] = result
    mpath.write_text(json.dumps(allm, indent=2))
    write_run_metadata(cfg, device, reports)


def Path_rel(p):
    """Store image paths relative to the repo so CSVs do not contain personal folder names."""
    from pathlib import Path
    try:
        return Path(p).relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def write_run_metadata(cfg, device, reports):
    """Date, git commit, library versions, GPU, seed and config for traceability."""
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip() or "no commits yet"
    except Exception:
        commit = "unknown"
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
            "torch": torch.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "seed": cfg["seed"], "config": cfg}
    (reports / "run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
