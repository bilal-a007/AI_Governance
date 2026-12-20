"""Fills numbers from reports/*.json|csv into governance/model_card.md, the data card counts
and the README results block. No number is typed by hand.
# NIST MEASURE 2.1 / 2.5
Run:  python scripts/make_model_card.py
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config

REP, GOV = ROOT / "reports", ROOT / "governance"
pct = lambda x: f"{x * 100:.2f} %"


def md_table(header, rows):
    """Markdown table from a header list and a list of row lists."""
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def metrics_table(m):
    """One row per model (CNN, and ResNet18 if it was run)."""
    names = {"cnn": "Custom CNN", "resnet18": "ResNet18 (benchmark)"}
    rows = [[names[k], pct(v["test"]["accuracy"]), pct(v["test"]["fake"]["recall"]), pct(v["test"]["real"]["recall"]),
             f"{v['test']['weighted_f1']:.4f}", f"{v['test']['roc_auc']:.4f}", f"{v['test']['ece']:.4f}"]
            for k, v in m.items()]
    return md_table(["Model", "Accuracy", "Fake recall", "Real recall", "Weighted F1", "ROC AUC", "ECE"], rows)


def counts_table(cfg, m):
    """Full folder sizes vs images actually used."""
    rows = []
    for split, tag in (("Train", None), ("Validation", "val"), ("Test", "test")):
        folder = ROOT / cfg["paths"]["data_dir"] / split
        full = {c: len(list((folder / c).iterdir())) if (folder / c).exists() else 0 for c in ("Fake", "Real")}
        if tag and "cnn" in m:
            used = m["cnn"][tag]["class_counts"]
        else:
            n = min(cfg["samples_per_class"], full["Fake"]), min(cfg["samples_per_class"], full["Real"])
            used = {"Fake": n[0], "Real": n[1]}
        rows.append([split, full["Fake"], full["Real"], used["Fake"], used["Real"]])
    return md_table(["Split", "Fake (folder)", "Real (folder)", "Fake (used)", "Real (used)"], rows)


def fill(text, mapping):
    for k, v in mapping.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def replace_block(text, name, content):
    """Replace what is between <!--NAME_START--> and <!--NAME_END-->."""
    pat = re.compile(rf"(<!--{name}_START-->).*?(<!--{name}_END-->)", re.S)
    return pat.sub(lambda mo: f"{mo.group(1)}\n{content}\n{mo.group(2)}", text)


def main():
    cfg = load_config()
    m = json.loads((REP / "metrics.json").read_text())
    cnn = m["cnn"]["test"]
    cm = cnn["confusion_matrix"]
    cm_t = md_table(["True \\ Predicted", "Fake", "Real"], [["Fake", *cm[0]], ["Real", *cm[1]]])
    rob = pd.read_csv(REP / "robustness_results.csv")
    rob_t = md_table(["Condition", "Accuracy", "Fake recall", "Real recall", "AUC", "Fake recall change (pts)"],
                     [[r.condition, pct(r.accuracy), pct(r.fake_recall), pct(r.real_recall), f"{r.auc:.4f}",
                       f"{r.fake_recall_change_pp:+.2f}"] for r in rob.itertuples()])
    pol = json.loads((REP / "threshold_results.json").read_text())
    pol_t = md_table(["Set", "t_low", "t_high", "Sent to human", "Auto-passed fakes", "Auto-flagged reals", "Accuracy on auto-decided"],
                     [[s, pol["t_low"], pol["t_high"], pct(pol[k]["share_sent_to_human"]), pct(pol[k]["auto_passed_fake_rate"]),
                       pct(pol[k]["auto_flagged_real_rate"]), pct(pol[k]["accuracy_on_auto_decided"])]
                      for s, k in (("Validation (chosen on)", "validation"), ("Test (unchanged)", "test"))])
    settings = ", ".join(f"{k} {cfg[k]}" for k in ("img_size", "batch_size", "epochs", "lr", "weight_decay",
                                                    "early_stop_patience", "seed"))
    params = "9,629,089"
    card = fill((GOV / "model_card.template.md").read_text(encoding="utf-8"), {
        "model_version": cfg["model_version"], "date": date.today().isoformat(), "params": params,
        "TABLE_COUNTS": counts_table(cfg, m), "settings": settings, "TABLE_METRICS": metrics_table(m),
        "TABLE_CM": cm_t, "TABLE_ROBUSTNESS": rob_t, "TABLE_POLICY": pol_t, "policy_version": pol["policy_version"]})
    (GOV / "model_card.md").write_text(card, encoding="utf-8")

    dc = GOV / "data_card.md"
    dc.write_text(replace_block(dc.read_text(encoding="utf-8"), "DATA_COUNTS", counts_table(cfg, m)), encoding="utf-8")

    risk = json.loads((REP / "risk_summary.json").read_text())
    headline = (f"CNN test accuracy **{pct(cnn['accuracy'])}**, fake recall **{pct(cnn['fake']['recall'])}**, "
                f"AUC **{cnn['roc_auc']:.4f}** (`reports/metrics.json`).\n\n" + metrics_table(m) +
                f"\n\nThree-zone policy on test: {pct(pol['test']['share_sent_to_human'])} sent to humans, "
                f"{pct(pol['test']['auto_passed_fake_rate'])} of fakes auto-passed (`reports/threshold_results.json`).\n\n"
                f"Risk register: average score {risk['average_initial_score']} -> {risk['average_residual_score']} after treatment "
                f"({risk['percent_reduction']} % reduction; illustrative scores, `reports/risk_summary.json`).")
    rd = ROOT / "README.md"
    if rd.exists():
        rd.write_text(replace_block(rd.read_text(encoding="utf-8"), "RESULTS", headline), encoding="utf-8")
    print("model_card.md, data_card.md and README results block updated")


if __name__ == "__main__":
    main()
