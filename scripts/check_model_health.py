"""Model health check + disengage rule.
# NIST MANAGE 2.4 (optional): a way to stop using a system that performs inconsistently.
Evaluates the saved CNN on a FIXED 1,000-image labelled sample of the test folder (500 fake +
500 real, seed 42) and compares fake recall with the floor in governance/policy_thresholds.json.
Use --folder to check a different labelled folder (must contain Fake/ and Real/).
Run:  python scripts/check_model_health.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.config import load_config, path
from src.data import BalancedDeepfakeDataset, build_transforms, make_loader
from src.evaluate import compute_metrics, load_trained, predict_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=None, help="labelled folder with Fake/ and Real/ (default: test split)")
    ap.add_argument("--per-class", type=int, default=500)
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = json.loads((path(cfg, "governance_dir") / "policy_thresholds.json").read_text())
    floor = policy["health_check"]["fake_recall_floor"]

    folder = Path(args.folder) if args.folder else path(cfg, "data_dir") / "Test"
    _, eval_tf = build_transforms(cfg["img_size"])
    ds = BalancedDeepfakeDataset(folder, args.per_class, eval_tf, cfg["seed"])
    model = load_trained("cnn", ROOT / cfg["weights_file"], cfg, device)
    p_real, labels = predict_loader(model, make_loader(ds, cfg), device)
    m = compute_metrics(labels, p_real)
    recall = m["fake"]["recall"]
    ok = recall >= floor
    result = {"folder": str(folder.name), "n": m["n"], "fake_recall": recall, "floor": floor,
              "status": "OK" if ok else "DISENGAGE"}
    (path(cfg, "reports_dir") / "health_check.json").write_text(json.dumps(result, indent=2))
    print(f"fake recall {recall:.4f} vs floor {floor:.4f} on {m['n']} images")
    print("OK" if ok else "DISENGAGE: fake recall below floor - stop using the model and escalate")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
