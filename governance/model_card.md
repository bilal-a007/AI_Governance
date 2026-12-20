# Model card - deepfake_cnn_v1

NIST items covered: MEASURE 2.1 (test sets, metrics, tools), MEASURE 2.5 (validity, limits), MEASURE 2.3 (robustness), MANAGE 1.3 (policy).
Generated 2026-12-19 by `scripts/make_model_card.py` from `reports/*.json|csv`.

## Model
Custom CNN (4 convolution blocks, 2 fully connected layers, sigmoid output = probability of **Real**), trained from scratch
for binary classification: Fake = 0, Real = 1. Trainable parameters: 9,629,089. Input 128x128 RGB.

## Training data and settings
| Split | Fake (folder) | Real (folder) | Fake (used) | Real (used) |
|---|---|---|---|---|
| Train | 70001 | 70001 | 15000 | 15000 |
| Validation | 19641 | 19787 | 15000 | 15000 |
| Test | 5492 | 5413 | 5492 | 5413 |
Settings (from `config.yaml`): img_size 128, batch_size 32, epochs 25, lr 0.001, weight_decay 0.0001, early_stop_patience 5, seed 42.

## Test results (threshold 0.5 on p_real)
| Model | Accuracy | Fake recall | Real recall | Weighted F1 | ROC AUC | ECE |
|---|---|---|---|---|---|---|
| Custom CNN | 93.07 % | 93.86 % | 92.26 % | 0.9307 | 0.9835 | 0.0084 |

Confusion matrix, CNN test set (rows = true class, columns = predicted):

| True \ Predicted | Fake | Real |
|---|---|---|
| Fake | 5155 | 337 |
| Real | 419 | 4994 |

Plots: `reports/confusion_matrix_test.png`, `reports/roc_curve_test.png`, `reports/calibration_test.png`.
Key metric: **fake recall** (a fake passed as real is the costly error, see `src/evaluate.py`).

## Robustness (MEASURE 2.3, no retraining)
| Condition | Accuracy | Fake recall | Real recall | AUC | Fake recall change (pts) |
|---|---|---|---|---|---|
| none (clean) | 93.07 % | 93.86 % | 92.26 % | 0.9835 | +0.00 |
| jpeg q90 | 93.09 % | 93.75 % | 92.41 % | 0.9835 | -0.11 |
| jpeg q70 | 93.04 % | 94.06 % | 92.00 % | 0.9837 | +0.20 |
| jpeg q50 | 92.93 % | 94.43 % | 91.41 % | 0.9833 | +0.56 |
| jpeg q30 | 92.95 % | 93.61 % | 92.28 % | 0.9828 | -0.25 |
| blur sigma1 | 91.44 % | 88.98 % | 93.94 % | 0.9766 | -4.88 |
| blur sigma2 | 78.80 % | 64.38 % | 93.42 % | 0.9057 | -29.48 |
| resize 256-64-256 | 76.44 % | 60.27 % | 92.85 % | 0.8806 | -33.59 |
| noise std0.02 | 92.95 % | 94.16 % | 91.72 % | 0.9834 | +0.29 |
| noise std0.05 | 92.09 % | 95.27 % | 88.86 % | 0.9822 | +1.40 |

## Three-zone policy (policy v1, thresholds chosen on validation only)
| Set | t_low | t_high | Sent to human | Auto-passed fakes | Auto-flagged reals | Accuracy on auto-decided |
|---|---|---|---|---|---|---|
| Validation (chosen on) | 0.2271 | 0.6818 | 5.93 % | 2.00 % | 2.00 % | 97.87 % |
| Test (unchanged) | 0.2271 | 0.6818 | 10.73 % | 2.29 % | 4.19 % | 96.37 % |

## Limits
See `governance/intended_use.md` (known limits). Fairness across groups was **not measured**. One dataset only.
Leakage between splits cannot be ruled out. Adversarial attacks not tested.

Version: deepfake_cnn_v1. Weights: `models/deepfake_cnn_v1.pth`.
