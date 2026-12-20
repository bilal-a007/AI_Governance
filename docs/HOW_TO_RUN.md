# How to run

## 1. Setup
Needs Python 3.11+ and a PyTorch build for CUDA 12.8 or newer (RTX 50-series, e.g. RTX 5060). Get the install command from pytorch.org (`cu128` index).

**Linux / normal setup**
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # then install torch/torchvision from the cu128 index
```
**Windows (our laptop)** - a Windows policy blocks some freshly pip-installed compiled packages, so we used an existing
conda env that already has CUDA PyTorch (`anaconda3\envs\yolo_env`) and put the pure-Python extras (gradio, pytest) in a local
`.deps/` folder (`pip install --target .deps gradio pytest`). `src/__init__.py` adds `.deps/` to the path automatically.
For `pytest` set `PYTHONPATH=.deps` (PowerShell: `$env:PYTHONPATH=".deps"`).

Check the GPU:
```
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
If CUDA is not available, training stops on purpose (it will not silently train on CPU).

## 2. Data
Unzip `Dataset.zip` so the folders are `data/Dataset/{Train,Validation,Test}/{Fake,Real}`. (`data/` is git-ignored.)

## 3. Run
```
python -m src.train --model cnn --quick     # pipeline check: 64x64, 3 epochs (not a result)
python scripts/run_all.py                   # full run: train + evaluate + robustness + policy + risks + health + docs
python scripts/run_all.py --skip-train      # reuse models/deepfake_cnn_v1.pth
python scripts/run_all.py --skip-train --resnet   # also the ResNet18 benchmark (needs internet once for ImageNet weights)
python app/app.py                           # demo app at http://127.0.0.1:7860
pytest -q
```
On Windows use `python` = the conda env's python.exe, run from the repo folder.

## 4. What gets written
`reports/` (metrics.json, predictions CSVs, plots, robustness, threshold tables, risk summary, run_metadata.json),
`governance/model_card.md`, `governance/policy_thresholds.json`, `governance/risk_register.csv` (scores), `governance/traceability_matrix.csv` (status).
