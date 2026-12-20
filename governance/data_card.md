# Data card

The counts table below is filled in by `scripts/make_model_card.py` from `reports/metrics.json`.

- **Source:** Kaggle "Deepfake and Real Images" by Manjil Karki; the images come from the
  OpenForensics dataset (Le et al., ICCV 2021; Zenodo record 5528418).
- **Layout:** `Train/`, `Validation/`, `Test/`, each with `Fake/` and `Real/` (full folder sizes and the counts we use are in the table below).
- **What we use:** up to 15,000 images per class per split, chosen with seed 42 from the *sorted*
  file list (so the choice is repeatable; it can differ from the Colab run). Test uses every image.
  See the table below for the exact counts used.
- **Labels:** Fake = 0, Real = 1. Image size 128x128 after resizing.
- **Known risks:** possible leakage between splits (no identity labels to check); downsizing loses
  detail; one source dataset only; real-image sources and generators are not described per image.
- **Privacy:** images are faces. The app stores only hashes. Training images stay in `data/`, which is not committed.
- **Licence and consent:** OpenForensics is published as open-access research data on Zenodo and asks users to cite
  Le et al. (ICCV 2021). The licence terms are those stated on the Zenodo record and the Kaggle page. We use the images only for
  non-commercial coursework and do not redistribute them. We have not seen per-person consent records for the faces, which is
  listed as a limit.

<!--DATA_COUNTS_START-->
| Split | Fake (folder) | Real (folder) | Fake (used) | Real (used) |
|---|---|---|---|---|
| Train | 70001 | 70001 | 15000 | 15000 |
| Validation | 19641 | 19787 | 15000 | 15000 |
| Test | 5492 | 5413 | 5492 | 5413 |
<!--DATA_COUNTS_END-->
