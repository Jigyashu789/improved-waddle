"""NeuroScan Streamlit app: classify brain MRI scans and show where the model looked."""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from neuroscan.config import CLASS_NAMES, DISPLAY_NAMES, MODEL_FILENAME
from neuroscan.preprocess import load_rgb, overlay_heatmap, to_batch

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / MODEL_FILENAME
# After training in Colab, upload neuroscan.keras to a GitHub Release (or set NEUROSCAN_MODEL_URL).
MODEL_URL = os.getenv(
    "NEUROSCAN_MODEL_URL",
    "https://github.com/Jigyashu789/improved-waddle/releases/latest/download/neuroscan.keras",
)
SAMPLES_DIR = Path("Test image")
RELEASE_FILES = ["class_names.json", "metrics.json", "confusion_matrix.png", "training_curves.png"]

st.set_page_config(page_title="NeuroScan · Brain MRI Classifier", page_icon="🧠", layout="wide")


def fetch_release_files():
    """Download the small report files published next to the model (best effort)."""
    base = MODEL_URL.rsplit("/", 1)[0]
    for name in RELEASE_FILES:
        target = MODEL_DIR / name
        if target.exists():
            continue
        try:
            urllib.request.urlretrieve(f"{base}/{name}", target)
        except Exception:
            pass  # optional extras; the app works without them


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    MODEL_DIR.mkdir(exist_ok=True)
    fetch_release_files()
    if not MODEL_PATH.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        with st.spinner("Downloading trained model..."):
            urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, MODEL_PATH)  # never leave a half-written model behind
    from neuroscan.model import load

    return load(str(MODEL_PATH))


def class_names():
    path = MODEL_DIR / "class_names.json"
    return json.loads(path.read_text()) if path.exists() else CLASS_NAMES


def analyze(image_source, caption: str):
    from neuroscan.model import grad_cam, predict

    img = load_rgb(image_source)
    batch = to_batch(img)
    model = get_model()
    names = class_names()
    label, probs = predict(model, batch, names)
    idx = names.index(label)

    col1, col2, col3 = st.columns([1, 1, 1.1])
    col1.image(img, caption=caption, use_container_width=True)
    try:
        col2.image(overlay_heatmap(img, grad_cam(model, batch, idx)),
                   caption="Grad-CAM: regions that drove the prediction", use_container_width=True)
    except Exception as exc:  # explanation is a bonus; never block the prediction on it
        col2.info(f"Heatmap unavailable ({exc.__class__.__name__}).")

    with col3:
        pretty = DISPLAY_NAMES.get(label, label)
        if label == "notumor":
            st.success(f"### {pretty}")
        else:
            st.error(f"### {pretty} tumor")
        st.metric("Confidence", f"{probs[idx]:.1%}")
        df = pd.DataFrame({"class": [DISPLAY_NAMES.get(n, n) for n in names], "probability": probs})
        st.bar_chart(df, x="class", y="probability", horizontal=True)


st.title("🧠 NeuroScan")
st.caption("Brain MRI tumor classification with transfer learning (EfficientNetV2) and Grad-CAM explanations")
st.warning("Educational project, not a medical device. Never use it for diagnosis.", icon="⚠️")

metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    m = json.loads(metrics_path.read_text())
    st.caption(f"Model test accuracy: **{m['test_accuracy']:.1%}** · macro F1: **{m['macro_f1']:.3f}** "
               f"on {m['test_images']} held-out images")

try:
    get_model()
except Exception as exc:
    st.error(
        "No trained model found yet. Train one with `notebooks/train_colab.ipynb` (free GPU, ~20 min), "
        "then upload `neuroscan.keras` to a GitHub Release or place it in `models/`.\n\n"
        f"Details: {exc}"
    )
    st.stop()

tab_upload, tab_samples, tab_about = st.tabs(["📤 Upload a scan", "📁 Sample scans", "ℹ️ About the model"])

with tab_upload:
    uploaded = st.file_uploader("Brain MRI (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        analyze(uploaded, "Uploaded scan")

with tab_samples:
    samples = sorted(p for p in SAMPLES_DIR.glob("*/*.jpg")) if SAMPLES_DIR.exists() else []
    if samples:
        choice = st.selectbox("Pick a sample", samples, format_func=lambda p: f"{p.parent.name} / {p.name}")
        analyze(choice, f"Sample from the '{choice.parent.name}' folder")
    else:
        st.info("No sample images found.")

with tab_about:
    st.markdown(
        """
**Classes:** glioma, meningioma, pituitary tumor, no tumor.

**Model:** EfficientNetV2-B0 pretrained on ImageNet, with a new softmax head.
It's trained in two phases: first the head on frozen features, then the whole
backbone fine-tuned at a 10x lower learning rate. Augmentation (flips, small
rotations, zoom, contrast) and class weighting reduce overfitting and class imbalance.

**Evaluation:** accuracy, per-class precision/recall/F1 and a confusion matrix
on the dataset's separate *Testing* split, which is never used during training.

**Explainability:** Grad-CAM weights the last convolutional feature maps by
their gradients, showing which regions most influenced the prediction.
        """
    )
    for name in ("confusion_matrix.png", "training_curves.png"):
        if (MODEL_DIR / name).exists():
            st.image(str(MODEL_DIR / name), use_container_width=True)
