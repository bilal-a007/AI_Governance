"""Robustness test: perturb TEST images at evaluation time only (no retraining).
# NIST MEASURE 2.3: performance under deployment-like conditions (compression, blur, resizing, noise).
Run:  python -m src.robustness
"""
import io
from functools import partial

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from src.config import FAKE, REAL, fake_score, load_config, path
from src.data import build_transforms, make_dataset, make_loader
from src.evaluate import compute_metrics, load_trained, predict_loader


# Perturbations are plain top-level functions + functools.partial, so Windows can send them to worker processes.
def jpeg_fn(img, idx, quality):
    """Re-compress as JPEG at the given quality."""
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=quality); buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur_fn(img, idx, sigma):
    """Gaussian blur with the given sigma."""
    return img.filter(ImageFilter.GaussianBlur(sigma))


def down_up_fn(img, idx, small=64):
    """Shrink to small x small, then back to the original size (loses detail)."""
    return img.resize((small, small), Image.BILINEAR).resize(img.size, Image.BILINEAR)


def noise_fn(img, idx, std, seed=42):
    """Add Gaussian noise (std on the 0-1 pixel scale). Seeded per image so runs repeat exactly."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = a + np.random.default_rng(seed + idx).normal(0, std, a.shape)
    return Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))


CONDITIONS = {
    "none (clean)": None,
    "jpeg q90": partial(jpeg_fn, quality=90), "jpeg q70": partial(jpeg_fn, quality=70),
    "jpeg q50": partial(jpeg_fn, quality=50), "jpeg q30": partial(jpeg_fn, quality=30),
    "blur sigma1": partial(blur_fn, sigma=1), "blur sigma2": partial(blur_fn, sigma=2),
    "resize 256-64-256": partial(down_up_fn, small=64),
    "noise std0.02": partial(noise_fn, std=0.02), "noise std0.05": partial(noise_fn, std=0.05),
}


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained("cnn", path(cfg, "models_dir") / "deepfake_cnn_v1.pth", cfg, device)
    _, eval_tf = build_transforms(cfg["img_size"])
    rows = []
    for name, fn in CONDITIONS.items():
        ds = make_dataset(cfg, "Test", eval_tf, perturb=fn)
        p_real, labels = predict_loader(model, make_loader(ds, cfg), device)
        m = compute_metrics(labels, p_real)
        rows.append({"condition": name, "accuracy": m["accuracy"], "fake_recall": m["fake"]["recall"],
                     "real_recall": m["real"]["recall"], "auc": m["roc_auc"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["accuracy_change_pp"] = (df["accuracy"] - base["accuracy"]) * 100
    df["fake_recall_change_pp"] = (df["fake_recall"] - base["fake_recall"]) * 100
    out = path(cfg, "reports_dir")
    df.to_csv(out / "robustness_results.csv", index=False)
    plot(df, out / "robustness.png")


def plot(df, out_png):
    """Grouped bars: accuracy, fake recall, real recall for each condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, w = np.arange(len(df)), 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (col, lab) in enumerate((("accuracy", "Accuracy"), ("fake_recall", "Fake recall"),
                                    ("real_recall", "Real recall"))):
        ax.bar(x + (i - 1) * w, df[col] * 100, w, label=lab)
    ax.set_xticks(x, df["condition"], rotation=30, ha="right")
    ax.set_ylabel("%"); ax.set_ylim(0, 105); ax.legend(loc="lower left"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Test-set performance under image perturbations (CNN, no retraining)")
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
