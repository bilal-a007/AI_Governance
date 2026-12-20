"""Reads governance/risk_register.csv, fills measured likelihoods, recomputes scores and bands,
writes reports/risk_summary.json and reports/risk_matrix.png.
# NIST MAP 5.1, MANAGE 1.3, MANAGE 1.4
Run:  python scripts/score_risks.py

Rows R1, R2, R4 get their likelihood (and, for R1/R2, residual likelihood) from measured
numbers in reports/*.json / *.csv - the number is written into the `evidence` column.
All other likelihoods/impacts are expert judgment (team judgment).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src import risk

REG = ROOT / "governance" / "risk_register.csv"
REP = ROOT / "reports"


def apply_measured(df):
    """Overwrite likelihood/evidence of R1, R2, R4 from measured results (if they exist)."""
    mfile, tfile, rfile = REP / "metrics.json", REP / "threshold_results.json", REP / "robustness_results.csv"
    if not (mfile.exists() and tfile.exists()):
        print("NOTE: metrics/threshold results missing - using the numbers already in the CSV.")
        return df
    m = json.loads(mfile.read_text())["cnn"]["test"]
    t = json.loads(tfile.read_text())["test"]
    i = df.set_index("id")
    fnr, fpr = m["fake_false_negative_rate"], m["real_false_positive_rate"]
    i.loc["R1", ["likelihood", "residual_likelihood"]] = [risk.likelihood_from_rate(fnr),
                                                          risk.likelihood_from_rate(t["auto_passed_fake_rate"])]
    i.loc["R1", "evidence"] = (f"test fake false-negative rate {fnr:.2%} (reports/metrics.json); "
                               f"auto-passed-fake rate with policy {t['auto_passed_fake_rate']:.2%} "
                               f"(reports/threshold_results.json)")
    i.loc["R2", ["likelihood", "residual_likelihood"]] = [risk.likelihood_from_rate(fpr),
                                                          risk.likelihood_from_rate(t["auto_flagged_real_rate"])]
    i.loc["R2", "evidence"] = (f"test real false-positive rate {fpr:.2%} (reports/metrics.json); "
                               f"auto-flagged-real rate with policy {t['auto_flagged_real_rate']:.2%} "
                               f"(reports/threshold_results.json)")
    if rfile.exists():
        rb = pd.read_csv(rfile).iloc[1:]                       # skip the clean row
        share = float((rb["fake_recall_change_pp"] < -5).mean())   # likelihood definition
        i.loc["R4", "likelihood"] = risk.likelihood_from_rate(share)
        i.loc["R4", "evidence"] = (f"{share:.0%} of {len(rb)} perturbation conditions lose more than 5 points of "
                                   f"fake recall (reports/robustness_results.csv). Likelihood = share of perturbation conditions with a drop of more than 5 points.")
    return i.reset_index()


def main():
    df = pd.read_csv(REG, dtype=str, keep_default_na=False)
    for c in ("likelihood", "impact", "residual_likelihood", "residual_impact"):
        df[c] = df[c].astype(int)
    df = apply_measured(df)
    df["score"] = [risk.score(l, i) for l, i in zip(df.likelihood, df.impact)]
    df["band"] = df.score.map(risk.band)
    df["residual_score"] = [risk.score(l, i) for l, i in zip(df.residual_likelihood, df.residual_impact)]
    df["residual_band"] = df.residual_score.map(risk.band)
    df.to_csv(REG, index=False)

    avg0, avg1 = df.score.mean(), df.residual_score.mean()
    summary = {"n_risks": len(df), "average_initial_score": round(avg0, 2),
               "average_residual_score": round(avg1, 2),
               "percent_reduction": round((avg0 - avg1) / avg0 * 100, 1),
               "initial_bands": df.band.value_counts().to_dict(),
               "residual_bands": df.residual_band.value_counts().to_dict(),
               "note": "Scores are illustrative / expert judgment (course method), not measured, "
                       "except where `evidence` cites a measured rate."}
    REP.mkdir(exist_ok=True)
    (REP / "risk_summary.json").write_text(json.dumps(summary, indent=2))
    print(df[["id", "risk", "score", "band", "residual_score", "residual_band"]].to_string(index=False))
    print(json.dumps(summary, indent=2))
    plot(df, REP / "risk_matrix.png")


def plot(df, out):
    """Two 5x5 heat-maps (before / after treatment) with risk ids in their cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Low": "#9fd89f", "Medium": "#f6e58d", "High": "#f5b27a", "Critical": "#e8786f"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (lcol, icol, title) in zip(axes, (("likelihood", "impact", "Before treatment"),
                                              ("residual_likelihood", "residual_impact", "After treatment (residual)"))):
        for l in range(1, 6):
            for i in range(1, 6):
                ax.add_patch(plt.Rectangle((i - .5, l - .5), 1, 1, color=colors[risk.band(l * i)], ec="white"))
        for (l, i), ids in df.groupby([lcol, icol]).id.apply(list).items():
            ax.text(i, l, "\n".join(", ".join(ids[k:k + 2]) for k in range(0, len(ids), 2)),
                    ha="center", va="center", fontsize=8, fontweight="bold")
        ax.set_xlim(.5, 5.5); ax.set_ylim(.5, 5.5)
        ax.set_xlabel("Impact (1-5)"); ax.set_ylabel("Likelihood (1-5)"); ax.set_title(title)
    fig.suptitle("Risk matrix (likelihood x impact; illustrative scores)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
