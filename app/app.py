"""Demo app (MVP): upload an image, get a three-zone result, log it, let a human override.
# NIST MANAGE 4.1 (override + monitoring log), GOVERN 3.2 (human-AI roles), MAP 2.2 (limits shown).
Run:  python app/app.py     (works on CPU or GPU, no internet needed)

The model never decides alone: confident results are labelled automatically, uncertain ones
say "Send to human review". We log a hash of the image, never the image.
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import torch
from PIL import Image

from src.config import fake_score, load_config
from src.data import build_transforms
from src.logging_utils import log_override, log_prediction
from src.model import DeepfakeCNN
from src.thresholds import assign_zone

CFG = load_config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
POLICY = json.loads((ROOT / "governance" / "policy_thresholds.json").read_text())
PRED_LOG = ROOT / CFG["paths"]["logs_dir"] / "predictions.csv"
OVERRIDE_LOG = ROOT / CFG["paths"]["logs_dir"] / "overrides.csv"
_, EVAL_TF = build_transforms(CFG["img_size"])


def load_notice():
    """Known-limits text shown to the user, taken from governance/intended_use.md (single source)."""
    text = (ROOT / "governance" / "intended_use.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- APP_NOTICE_START -->(.*?)<!-- APP_NOTICE_END -->", text, re.S)
    return m.group(1).strip() if m else "See governance/intended_use.md for known limits."


def load_model():
    model = DeepfakeCNN(CFG["img_size"])
    model.load_state_dict(torch.load(ROOT / CFG["weights_file"], map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


MODEL = load_model()
NOTICE = load_notice()


def classify(image_bytes):
    """Return (zone, fake_score) for the raw bytes of an image file."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with torch.no_grad():
        p_real = MODEL(EVAL_TF(img).unsqueeze(0).to(DEVICE)).item()
    fs = fake_score(p_real)                      # fake_score = 1 - p_real
    return assign_zone(fs, POLICY["t_low"], POLICY["t_high"]), fs


def on_predict(file_path):
    if not file_path:
        return "Upload an image first.", "", "", "", None
    data = Path(file_path).read_bytes()
    zone, fs = classify(data)
    h = log_prediction(PRED_LOG, data, fs, zone, CFG["model_version"], POLICY["policy_version"])
    return zone, f"{fs * 100:.1f}% fake score", f"policy {POLICY['policy_version']} | model {CFG['model_version']}", NOTICE, {"hash": h, "zone": zone}


def on_override(state, decision, reason):
    if not state:
        return "Run a prediction first."
    try:
        log_override(OVERRIDE_LOG, state["hash"], state["zone"], decision, reason)
    except ValueError as e:
        return f"Not saved: {e}"
    return f"Saved: reviewer decision '{decision}' for image {state['hash'][:12]}..."


with gr.Blocks(title="Deepfake detector - decision support") as demo:
    gr.Markdown("# Deepfake detector - decision support\nThis tool never makes a final decision alone.")
    state = gr.State(None)
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="filepath", label="Face image")
            btn = gr.Button("Check image", variant="primary")
            gr.Examples([str(p) for p in sorted((ROOT / "app" / "examples").glob("*.*"))], inputs=img)
        with gr.Column():
            zone_box = gr.Textbox(label="Result")
            score_box = gr.Textbox(label="Fake score")
            ver_box = gr.Textbox(label="Versions")
            notice_box = gr.Textbox(label="Known limits", lines=6)
    gr.Markdown("### Reviewer override (a reason is required)")
    with gr.Row():
        decision = gr.Radio(["Real", "Fake"], label="Reviewer decision")
        reason = gr.Textbox(label="Reason")
        save = gr.Button("Save decision")
    status = gr.Textbox(label="Status")
    btn.click(on_predict, img, [zone_box, score_box, ver_box, notice_box, state])
    save.click(on_override, [state, decision, reason], status)

if __name__ == "__main__":
    demo.launch()
