"""Three-zone decision policy, chosen on VALIDATION only, applied unchanged to TEST.
# NIST MAP 1.5 (risk tolerance = target %), MANAGE 1.3 (response to the top risk),
# MANAGE 4.1 (human review of uncertain cases).

Zones on fake_score (= 1 - p_real):
  fake_score >= t_high -> "Likely Fake"          (automatic)
  fake_score <= t_low  -> "Likely Real"          (automatic)
  otherwise            -> "Send to human review"
Run:  python -m src.thresholds
"""
import json
import math

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path

LIKELY_FAKE, LIKELY_REAL, REVIEW = "Likely Fake", "Likely Real", "Send to human review"
TARGETS_PCT = [1, 2, 5, 10]


def assign_zone(fscore, t_low, t_high):
    """Zone for one fake_score."""
    if fscore >= t_high:
        return LIKELY_FAKE
    if fscore <= t_low:
        return LIKELY_REAL
    return REVIEW


def choose_thresholds(val_fake_scores, val_real_scores, target_pct):
    """t_low: largest value where at most target% of FAKES fall at or below it.
    t_high: smallest value where at most target% of REALS fall at or above it.
    Rounded to 4 decimals in the safe direction (never breaks the target)."""
    frac = target_pct / 100
    f = np.sort(val_fake_scores)                       # ascending
    k = math.floor(frac * len(f))                      # fakes we may auto-pass
    t_low = math.floor((f[k] - 1e-12) * 1e4) / 1e4     # strictly below the (k+1)-th lowest fake
    r = np.sort(val_real_scores)[::-1]                 # descending
    k = math.floor(frac * len(r))                      # reals we may auto-flag
    t_high = math.ceil((r[k] + 1e-12) * 1e4) / 1e4     # strictly above the (k+1)-th highest real
    return t_low, t_high


def zone_stats(df, t_low, t_high):
    """Policy numbers for a table with columns true_label, fake_score."""
    zones = df["fake_score"].map(lambda s: assign_zone(s, t_low, t_high))
    fake, real = df["true_label"] == "Fake", df["true_label"] == "Real"
    auto = zones != REVIEW
    auto_correct = ((zones == LIKELY_FAKE) & fake) | ((zones == LIKELY_REAL) & real)
    return {"share_sent_to_human": float((~auto).mean()),
            "auto_passed_fake_rate": float(((zones == LIKELY_REAL) & fake).sum() / fake.sum()),
            "auto_flagged_real_rate": float(((zones == LIKELY_FAKE) & real).sum() / real.sum()),
            "accuracy_on_auto_decided": float(auto_correct.sum() / auto.sum()) if auto.any() else None,
            "n_auto_decided": int(auto.sum()), "n": int(len(df))}


def main():
    cfg = load_config()
    reports = path(cfg, "reports_dir")
    val = pd.read_csv(reports / "val_predictions.csv")
    test = pd.read_csv(reports / "test_predictions.csv")
    vf = val.loc[val.true_label == "Fake", "fake_score"].to_numpy()
    vr = val.loc[val.true_label == "Real", "fake_score"].to_numpy()

    rows = []
    for t in TARGETS_PCT:
        lo, hi = choose_thresholds(vf, vr, t)
        s = zone_stats(val, lo, hi)
        rows.append({"target_pct": t, "t_low": lo, "t_high": hi, "valid_review_band": lo < hi, **s})
    pd.DataFrame(rows).to_csv(reports / "threshold_tradeoff.csv", index=False)

    chosen = cfg["policy"]["target_pct"]
    lo, hi = choose_thresholds(vf, vr, chosen)
    assert lo < hi, f"target {chosen}% gives no review band (t_low {lo} >= t_high {hi}); pick a smaller target in config.yaml"
    val_fake_recall = float((vf > 0.5).mean())   # fakes with p_real < 0.5, i.e. called fake
    policy = {"policy_version": cfg["policy"]["policy_version"], "chosen_on": "validation set",
              "target_pct_auto_passed_fakes": chosen, "t_low": lo, "t_high": hi,
              "health_check": {"validation_fake_recall": val_fake_recall,
                               "floor_margin_pts": cfg["policy"]["health_floor_margin_pts"],
                               "fake_recall_floor": round(val_fake_recall - cfg["policy"]["health_floor_margin_pts"] / 100, 4),
                               "status": "adopted (policy v1)"}}
    (path(cfg, "governance_dir") / "policy_thresholds.json").write_text(json.dumps(policy, indent=2))
    result = {"policy_version": policy["policy_version"], "target_pct": chosen, "t_low": lo, "t_high": hi,
              "validation": zone_stats(val, lo, hi), "test": zone_stats(test, lo, hi)}
    (reports / "threshold_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
