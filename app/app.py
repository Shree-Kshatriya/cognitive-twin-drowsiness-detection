
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_utils import build_transform
from model import load_checkpoint

st.set_page_config(
    page_title="Cognitive Twin",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Cognitive Twin")
st.subheader("Image-Based Visual Alertness Estimation")

st.write(
    "Upload an eye image to estimate whether the visible eye state "
    "is open or closed. This is a visual indicator, not a direct "
    "measurement of a person's complete cognitive state."
)

uploaded = st.file_uploader(
    "Upload an eye image",
    type=["png", "jpg", "jpeg", "bmp", "webp"]
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")
    import hashlib

    image_bytes = uploaded.getvalue()

    st.write("DEBUG - Uploaded filename:", uploaded.name)
    st.write(
    "DEBUG - Uploaded SHA256:",
    hashlib.sha256(image_bytes).hexdigest()
)

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    checkpoint_path = ROOT / "models" / "best_cnn.pth"

    if not checkpoint_path.exists():
        st.error("CNN checkpoint not found: models/best_cnn.pth")

    else:
        try:
            model, checkpoint = load_checkpoint(
                checkpoint_path,
                device="cpu"
            )

            image_size = checkpoint.get("image_size", 160)

            transform = build_transform(
                image_size,
                train=False
            )

            tensor = transform(image).unsqueeze(0)

            model.eval()

            with torch.no_grad():
                logits = model(tensor)
                probabilities = torch.softmax(logits, dim=1)[0]

            closed_probability = probabilities[0].item()
            open_probability = probabilities[1].item()

            index = int(probabilities.argmax())

            st.divider()

            if index == 1:
                st.success("Prediction: OPEN EYES — visual alertness indicator")
            else:
                st.warning("Prediction: CLOSED EYES — visual drowsiness indicator")

            st.metric(
                "Model confidence",
                f"{probabilities[index].item() * 100:.2f}%"
            )

            st.subheader("Class probabilities")

            st.write(f"Open eyes: {open_probability * 100:.4f}%")
            st.progress(open_probability)

            st.write(f"Closed eyes: {closed_probability * 100:.4f}%")
            st.progress(closed_probability)

            with st.expander("Technical information"):
                st.write("Model: CNN")
                st.write(f"Checkpoint: {checkpoint_path}")
                st.write(f"Image size: {image_size} × {image_size}")
                st.write(f"Predicted class index: {index}")

            st.caption(
                "Confidence is the model's predicted probability, "
                "not a guarantee of correctness. A single image cannot "
                "establish actual drowsiness or cognitive state."
            )

        except Exception as exc:
            st.exception(exc)

st.divider()

st.markdown(
    "**Research scope:** A lightweight image-classification proof "
    "of concept within the broader Cognitive Twin research direction."
)

st.markdown(
    "The current version does not use EEG, ECG, video timing, "
    "or multimodal fusion."
)
