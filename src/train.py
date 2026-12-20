"""Training loop (same as the notebook): BCELoss, Adam, ReduceLROnPlateau, early stopping.
Best model = lowest validation loss. Run:  python -m src.train --model cnn [--quick]"""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.config import ROOT, load_config, path
from src.data import build_transforms, make_dataset, make_loader
from src.model import EXPECTED_CNN_PARAMS, build_model, count_params


def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over a loader. Trains if optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct += ((outputs >= 0.5).float() == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total


def train(model, train_loader, val_loader, device, cfg, ckpt_path, epochs, early_stop):
    """Train with early stopping. Saves the best weights (lowest val loss) to ckpt_path."""
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=cfg["scheduler_patience"], factor=cfg["scheduler_factor"])
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, wait = float("inf"), 0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, device, criterion)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)
        scheduler.step(va_loss)
        print(f"Epoch [{epoch:02d}/{epochs}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}", flush=True)
        if va_loss < best:
            best, wait = va_loss, 0
            torch.save(model.state_dict(), ckpt_path)
            print("  best model saved", flush=True)
        else:
            wait += 1
            if wait >= early_stop:
                print(f"Early stopping at epoch {epoch}.")
                break
    return history


def plot_curves(history, out_png, title):
    """Loss and accuracy curves (train vs validation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, key, name in zip(ax, ("loss", "acc"), ("Loss", "Accuracy")):
        a.plot(history["train_" + key], label="Train")
        a.plot(history["val_" + key], label="Validation")
        a.set_title(name); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    ap.add_argument("--quick", action="store_true", help="64x64, 3 epochs, small sample (pipeline check only)")
    args = ap.parse_args()

    cfg = load_config()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available - stopping (will not silently train on CPU).")
    device = torch.device("cuda")

    q = cfg["quick"] if args.quick else {}
    img_size = q.get("img_size", cfg["img_size"])
    epochs = q.get("epochs", cfg["epochs"])
    early_stop = q.get("early_stop_patience", cfg["early_stop_patience"])
    n_per_class = q.get("samples_per_class", cfg["samples_per_class"])

    # Reproducibility: same seeds as the notebook
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    reports = path(cfg, "reports_dir") / ("quick" if args.quick else "")
    models = path(cfg, "models_dir") / ("quick" if args.quick else "")
    reports.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)

    train_tf, eval_tf = build_transforms(img_size)
    train_ds = make_dataset(cfg, "Train", train_tf, n_per_class)
    val_ds = make_dataset(cfg, "Validation", eval_tf, n_per_class)
    print("Train:", len(train_ds), train_ds.class_counts(), "| Val:", len(val_ds), val_ds.class_counts())

    model = build_model(args.model, img_size).to(device)
    n_params = count_params(model)
    print(f"{args.model}: {n_params:,} trainable parameters")
    if args.model == "cnn" and img_size == 128:
        assert n_params == EXPECTED_CNN_PARAMS, f"Parameter count {n_params} != {EXPECTED_CNN_PARAMS}"

    ckpt_name = "deepfake_cnn_v1.pth" if args.model == "cnn" else "best_resnet18.pth"
    history = train(model, make_loader(train_ds, cfg, shuffle=True), make_loader(val_ds, cfg),
                    device, cfg, models / ckpt_name, epochs, early_stop)

    prefix = "" if args.model == "cnn" else "resnet18_"
    with open(reports / f"{prefix}history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, reports / f"{prefix}training_curves.png", f"{args.model} training curves")
    print("Saved weights to", models / ckpt_name)


if __name__ == "__main__":
    main()
