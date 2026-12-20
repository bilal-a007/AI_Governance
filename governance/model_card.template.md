# Model card - {{model_version}}

NIST items covered: MEASURE 2.1 (test sets, metrics, tools), MEASURE 2.5 (validity, limits), MEASURE 2.3 (robustness), MANAGE 1.3 (policy).
Generated {{date}} by `scripts/make_model_card.py` from `reports/*.json|csv`.

## Model
Custom CNN (4 convolution blocks, 2 fully connected layers, sigmoid output = probability of **Real**), trained from scratch
for binary classification: Fake = 0, Real = 1. Trainable parameters: {{params}}. Input 128x128 RGB.

## Training data and settings
{{TABLE_COUNTS}}
Settings (from `config.yaml`): {{settings}}.

## Test results (threshold 0.5 on p_real)
{{TABLE_METRICS}}

Confusion matrix, CNN test set (rows = true class, columns = predicted):

{{TABLE_CM}}

Plots: `reports/confusion_matrix_test.png`, `reports/roc_curve_test.png`, `reports/calibration_test.png`.
Key metric: **fake recall** (a fake passed as real is the costly error, see `src/evaluate.py`).

## Robustness (MEASURE 2.3, no retraining)
{{TABLE_ROBUSTNESS}}

## Three-zone policy (policy {{policy_version}}, thresholds chosen on validation only)
{{TABLE_POLICY}}

## Limits
See `governance/intended_use.md` (known limits). Fairness across groups was **not measured**. One dataset only.
Leakage between splits cannot be ruled out. Adversarial attacks not tested.

Version: {{model_version}}. Weights: `models/deepfake_cnn_v1.pth`.
