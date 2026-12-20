# Intended use and known limits (NIST MAP 1.1, 1.5, 2.2)

> Version 1.0, December 2026.

## Purpose, users, context (MAP 1.1)

A **decision-support tool for a trust-and-safety / content-screening team**. It reads one face image
and returns a fake score. Confident results are labelled automatically; uncertain ones go to a
**human reviewer**. Intended input: face images of about 256x256 pixels from the same kind of source
as the training data (Kaggle "Deepfake and Real Images", see `data_card.md`).

**It is NOT for:** a legal or identity verdict about a person; images from generators it has not
seen; decisions about demographic groups; unattended automatic removal of content.

## Stakeholders and harm from errors

- People whose real photo is wrongly flagged as fake (reputation, wrongful accusation).
- People and organisations harmed when a fake is passed as real (deception, fraud, harassment).
- Reviewers, who may over-trust the score (automation bias).

## Risk tolerance (MAP 1.5)

At most **2 %** of fake images may be automatically passed as "real" before human review, measured on
the **validation** set (`config.yaml` -> `policy.target_pct`). A 5 % target was tried first but gives no review band: the model's own error rate at 0.5 is already about 5 %, so the two cut-offs cross (see the trade-off table). The 1 / 2 / 5 / 10 % trade-off is in
`reports/threshold_tradeoff.csv`; the thresholds actually used are in `governance/policy_thresholds.json`.

## Known limits (MAP 2.2)

<!-- APP_NOTICE_START -->
- Images are shrunk to 128x128 before the model sees them; small details are lost.
- Trained and tested on one dataset only; unseen fake generators may be missed.
- Test scores may be optimistic if the same people or sources appear in train and test.
- Accuracy drops with compression, blur, resizing and noise (see reports/robustness_results.csv).
- Not tested against deliberate attacks. Fairness across demographic groups was NOT measured.
- A human reviewer makes the final call on every uncertain case.
<!-- APP_NOTICE_END -->

Details:
- **Fairness across groups was not measured**: the dataset has no demographic labels. This is a
  documented "risk we cannot measure" (MEASURE 1.1 / 2.11), not a claim that the model is fair.
- Robustness: numbers are in `reports/robustness_results.csv` (JPEG, blur, resize, noise).
- Possible identity/source leakage cannot be checked because there are no identity labels.
- Adversarial evasion is out of scope and unmeasured.
