# Deepfake image detection with a NIST AI RMF governance layer

**Course:** AI Governance and Risk Management (AI5010), MS Data Science, FAST-NUCES Karachi, Fall 2026
**Team:** Bilal Ahmed (24k-8006), Arqam Javed (24k-8055)

A custom CNN classifies face images as real or fake. Around it we build a small governance layer based on the
NIST AI Risk Management Framework: documents, tests and a demo app. The detector is a decision-support tool:
confident results are labelled automatically, uncertain ones go to a human reviewer.

## Headline results
<!-- RESULTS_START -->
CNN test accuracy **93.07 %**, fake recall **93.86 %**, real recall **92.26 %**, AUC **0.9835**, ECE 0.0084 (`reports/metrics.json`, 10,905 test images).

Three-zone policy on test: 10.7 % sent to a human, 2.3 % of fakes auto-passed (`reports/threshold_results.json`).

Risk register: average score 12.33 -> 9.33 after treatment (24.3 % reduction; scores are expert judgment, `reports/risk_summary.json`).
<!-- RESULTS_END -->

## The three-zone policy (one line)
`fake_score >= t_high` -> Likely Fake | `fake_score <= t_low` -> Likely Real | otherwise -> **Send to human review**
(thresholds chosen on the validation set only: `governance/policy_thresholds.json`).

## How this maps to NIST (14 items + 1 optional)
Full table with files and evidence: [`governance/traceability_matrix.csv`](governance/traceability_matrix.csv).

| Function | Items | Main artifact |
|---|---|---|
| GOVERN (who is responsible) | 1.1, 2.1, 3.2 | [`00_governance_policy.md`](governance/00_governance_policy.md) |
| MAP (what is it for, what can go wrong) | 1.1, 1.5, 2.2, 5.1 | [`intended_use.md`](governance/intended_use.md), [`risk_register.csv`](governance/risk_register.csv) |
| MEASURE (how we test) | 1.1, 2.1, 2.3, 2.5 | [`model_card.md`](governance/model_card.md), `reports/robustness_results.csv` |
| MANAGE (what we do about the rest) | 1.3, 1.4, 4.1 (+ 2.4 optional) | `src/thresholds.py`, `app/app.py`, `scripts/check_model_health.py` |

Also: [`crosswalk.md`](governance/crosswalk.md) (NIST <-> ISO <-> EU AI Act <-> OECD <-> Pakistan policy), [`data_card.md`](governance/data_card.md).

## Quick start
See [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md). Short version:
```
python scripts/run_all.py --skip-train     # evaluate the saved model and build every report
python app/app.py                          # demo app
pytest -q                                  # small tests
```

## Repo structure
```
config.yaml   src/ (data, model, train, evaluate, robustness, thresholds, risk, logging_utils)
app/app.py    scripts/ (run_all, score_risks, make_model_card, check_model_health, update_traceability_status, make_report_figures)
governance/   reports/ (generated)   logs/   tests/   notebooks/   docs/
```

## Report and walkthrough
IEEE-format report: `docs/report/Report_IEEE.docx` (PDF copy alongside). Executed demo notebook with outputs: `notebooks/01_walkthrough.ipynb`.

## Limitations
One dataset; images downsized to 128x128; possible leakage between splits; unseen generators and attacks not tested;
fairness across groups not measured (no demographic labels); risk scores are expert judgment, not measurements.

The trained weights (`models/`) and the dataset (`data/`) are not included in this folder. See `docs/HOW_TO_RUN.md` to retrain.
