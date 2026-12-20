"""Compact figures for the IEEE report (one column wide). Built only from reports/ files and governance/ files.
Run:  python scripts/make_report_figures.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import risk
from src.config import fake_score
from src.evaluate import roc_curve_fake

OUT = ROOT / "docs" / "report" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})


def fig_pipeline():
    """Block diagram: detector + governance functions."""
    fig, ax = plt.subplots(figsize=(3.45, 2.1)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    def box(x, y, w, h, t, c="#dce9f7"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k", lw=0.6)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.3)
    box(0.1, 3.9, 1.8, 1.2, "Face\nimage"); box(2.4, 3.9, 2.1, 1.2, "CNN\n(p_real)"); box(5.0, 3.9, 2.3, 1.2, "fake_score\n=1-p_real")
    box(7.8, 4.7, 2.1, 0.9, "Likely Fake", "#f4c7c3"); box(7.8, 3.6, 2.1, 0.9, "Human review", "#fff2cc"); box(7.8, 2.5, 2.1, 0.9, "Likely Real", "#d9ead3")
    for a, b in ((1.9, 2.4), (4.5, 5.0)): ax.annotate("", (b, 4.5), (a, 4.5), arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.annotate("", (7.8, 4.05), (7.3, 4.4), arrowprops=dict(arrowstyle="->", lw=0.6))
    box(0.1, 0.1, 2.2, 1.3, "GOVERN\npolicy, roles", "#eeeeee"); box(2.5, 0.1, 2.2, 1.3, "MAP\nuse, risks", "#eeeeee")
    box(4.9, 0.1, 2.3, 1.3, "MEASURE\nmetrics, tests", "#eeeeee"); box(7.4, 0.1, 2.5, 1.3, "MANAGE\npolicy, logs", "#eeeeee")
    ax.text(5, 2.0, "NIST AI RMF governance layer (14 items, each with a file)", ha="center", fontsize=6.3, style="italic")
    fig.savefig(OUT / "fig_pipeline.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def fig_results():
    """(a) ROC on test, (b) confusion matrix on test."""
    t = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    labels = (t.true_label == "Real").astype(int).to_numpy()
    fpr, tpr = roc_curve_fake(labels, t.fake_score.to_numpy())
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())["cnn"]["test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.7))
    a.plot(fpr, tpr, lw=1); a.plot([0, 1], [0, 1], "k--", lw=0.5)
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.set_title(f"(a) ROC, AUC={m['roc_auc']:.3f}", fontsize=7)
    cm = np.array(m["confusion_matrix"]); b.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            b.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    b.set_xticks([0, 1], ["Fake", "Real"]); b.set_yticks([0, 1], ["Fake", "Real"]); b.set_xlabel("Predicted"); b.set_ylabel("True"); b.set_title("(b) Confusion matrix", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_results.png", dpi=300); plt.close(fig)


def fig_robust():
    """Fake recall and accuracy per perturbation."""
    d = pd.read_csv(ROOT / "reports" / "robustness_results.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.0)); y = np.arange(len(d))[::-1]
    ax.barh(y + 0.2, d.accuracy * 100, 0.4, label="Accuracy"); ax.barh(y - 0.2, d.fake_recall * 100, 0.4, label="Fake recall")
    ax.set_yticks(y, d.condition); ax.set_xlim(50, 100); ax.set_xlabel("%"); ax.legend(loc="lower left", fontsize=6, frameon=False); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_robust.png", dpi=300); plt.close(fig)


def fig_risk():
    """Before / after treatment risk matrix."""
    df = pd.read_csv(ROOT / "governance" / "risk_register.csv")
    col = {"Low": "#9fd89f", "Medium": "#f6e58d", "High": "#f5b27a", "Critical": "#e8786f"}
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.8))
    for ax, (lc, ic, ti) in zip(axs, (("likelihood", "impact", "Before"), ("residual_likelihood", "residual_impact", "After treatment"))):
        for l in range(1, 6):
            for i in range(1, 6):
                ax.add_patch(plt.Rectangle((i - .5, l - .5), 1, 1, color=col[risk.band(l * i)], ec="white"))
        for (l, i), ids in df.groupby([lc, ic]).id.apply(list).items():
            ax.text(i, l, "\n".join(ids), ha="center", va="center", fontsize=5.5, fontweight="bold")
        ax.set_xlim(.5, 5.5); ax.set_ylim(.5, 5.5); ax.set_xlabel("Impact"); ax.set_ylabel("Likelihood"); ax.set_title(ti, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_risk.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_pipeline, fig_results, fig_robust, fig_risk):
        f()
    print("figures written to", OUT)
