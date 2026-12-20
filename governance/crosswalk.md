# Crosswalk: NIST AI RMF <-> ISO/IEC <-> EU AI Act <-> OECD <-> Pakistan policy

Approximate, teaching-level mapping based on the course's comparison slides. It is not a legal analysis.
EU article numbers were checked against the published text of Regulation (EU) 2024/1689.

| Topic | NIST AI RMF | ISO/IEC 42001 / 23894 | EU AI Act | OECD principle | Pakistan AI policy | Where in this repo |
|---|---|---|---|---|---|---|
| Accountability | GOVERN | Leadership / PLAN | Provider / deployer obligations | 1.5 Accountability | - | `00_governance_policy.md` |
| Context and purpose | MAP | Context / PLAN | Intended purpose and classification | - | - | `intended_use.md` |
| Hazards and risks | MAP | ISO/IEC 23894 | Art. 9 | 1.4 Robustness, security, safety | - | `risk_register.csv` |
| Risk assessment | MEASURE | ISO/IEC 23894 | Art. 9 | 1.4 | - | `scripts/score_risks.py` |
| Data governance | MAP / MEASURE | AIMS controls | Art. 10 | 1.2 Privacy, fairness | - | `data_card.md` |
| Performance testing | MEASURE | CHECK | Art. 15 | 1.4 | - | `src/evaluate.py`, `src/robustness.py` |
| Human oversight | GOVERN / MANAGE | Operational controls | Art. 14 | 1.3 Transparency | 3.2 Transparency and human oversight | `src/thresholds.py`, `app/app.py` |
| Documentation | GOVERN | Documented AIMS | Art. 11 | 1.3 | - | `model_card.md`, this folder |
| Logging | MEASURE / MANAGE | Operational controls | Art. 12 | 1.5 | - | `src/logging_utils.py` |
| Risk treatment | MANAGE | DO / ACT + 23894 | Art. 9 | 1.4 | - | risk register treatment columns |
| Transparency to deployers | - | - | Art. 13 | 1.3 | - | model card, app notice |
| Testing before deployment | MEASURE / MANAGE | CHECK | - | - | 3.8 Sandboxes for AI deployment | `HOW_TO_RUN.md` (local demo) |
