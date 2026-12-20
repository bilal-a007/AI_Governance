"""Runs the whole pipeline end to end, step by step.
  python scripts/run_all.py                 # train CNN, then everything else
  python scripts/run_all.py --skip-train    # use the saved models/deepfake_cnn_v1.pth
  python scripts/run_all.py --quick         # only a 64x64, 3-epoch pipeline check (not a result)
  add --resnet to also train + evaluate the ResNet18 benchmark (needs internet for ImageNet weights)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd):
    """Run one step; stop the whole pipeline if it fails."""
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"Step failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resnet", action="store_true")
    a = ap.parse_args()
    if a.quick:
        run("-m", "src.train", "--model", "cnn", "--quick")
        return
    if not a.skip_train:
        run("-m", "src.train", "--model", "cnn")
    run("-m", "src.evaluate", "--model", "cnn")
    if a.resnet:
        run("-m", "src.train", "--model", "resnet18")
        run("-m", "src.evaluate", "--model", "resnet18")
    run("-m", "src.robustness")
    run("-m", "src.thresholds")
    run("scripts/score_risks.py")
    run("scripts/check_model_health.py")
    run("scripts/make_model_card.py")
    run("scripts/update_traceability_status.py")


if __name__ == "__main__":
    main()
