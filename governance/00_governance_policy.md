# Governance policy (NIST GOVERN 1.1, 2.1, 3.2)

> Version 1.0, December 2026. Owners: Arqam Javed and Bilal Ahmed.
> Scope: a student course project (AI5010). Not legal advice.

## 1. Legal and regulatory context (GOVERN 1.1)

This is a short, hedged note. The detector is a classifier of face images; whether any law
treats it as high-risk depends on **who uses it and for what**, not on the model itself.

- **EU AI Act.** The risk class depends on the *intended purpose* (Art. 6 and Annex III). We do
  not claim "high-risk" or "not high-risk" for the detector in general. The answer would change
  if, for example, a law-enforcement body used it to judge how reliable evidence is. The
  transparency duties for AI-generated content / deepfakes (Art. 50) fall mainly on those who
  *generate or publish* synthetic content; a detector only supports verification. The article numbers used in this folder
  (Art. 6, 9, 10, 11, 12, 13, 14, 15 and 50) were checked against the published text of Regulation (EU) 2024/1689.
- **Pakistan National AI Policy.** Pillar 3 (Secure AI Ecosystem): section 3.2 (transparency and human
  oversight) matches our human-review zone; section 3.8 (sandboxes for AI deployment) matches the
  idea of testing the tool in a limited setting first.
- **Data protection.** Faces are personal data. The demo app does not store images: it logs only a
  SHA-256 hash (`src/logging_utils.py`). Licence/consent of the training images: see
  `data_card.md`.

## 2. Roles and responsibilities (GOVERN 2.1)

Modelled on the course's GOVERN component list.

| Component | Who | Responsible for |
|---|---|---|
| System owner | Arqam Javed and Bilal Ahmed (project team) | Intended use, risk tolerance, approving changes |
| Technical responsibility | Arqam Javed | Model, code, tests, health check |
| Data responsibility | Bilal Ahmed | Data card, dataset licence/consent check, privacy of logs |
| Human oversight (reviewer) | Reviewer role (a content-screening team member; in the demo, the presenter) | Decides "Send to human review" cases; records reason |
| Complaint / appeal | System owner | A person who disagrees with a result can ask for a second human review |
| Audit | Course instructor / independent reviewer | Reads `traceability_matrix.csv` and the logs |
| Security | Technical responsibility | Keeps weights and logs access-controlled |
| Documentation | System owner | Keeps `governance/` and `reports/` up to date (docs-as-code in git) |
| Monitoring | Technical responsibility | Runs `scripts/check_model_health.py` on a schedule |
| Risk tolerance | System owner | Sets the target % in `config.yaml` (see `intended_use.md`) |

## 3. Human-AI roles (GOVERN 3.2)

- **The model decides nothing final.** It gives a fake score and a zone.
- **Likely Fake / Likely Real** are automatic labels shown with the score; they are not verdicts.
- **Send to human review**: the reviewer decides (Real or Fake) and must write a short reason.
- **Who can override:** any reviewer, for any result, in the app. Overrides are saved with the image
  hash in `logs/overrides.csv` (no image stored).
- Reviewers see the score and a known-limits notice to reduce over-trust (automation bias).

## 4. Escalation and disengage rule (MANAGE 2.4, optional)

- Run `python scripts/check_model_health.py` on a labelled sample. The floor is stored in
  `governance/policy_thresholds.json` (validation fake recall minus 5 points).
- If fake recall is below the floor the script prints `DISENGAGE`: **stop using the model for
  screening and escalate to the system owner**. Use is resumed only after the owner has reviewed
  the cause (new data, retraining, or a changed policy) and recorded the decision.
- Also escalate if reviewers override more than they agree on a sustained basis (check `logs/overrides.csv`).
