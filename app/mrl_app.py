import sys
import hashlib
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import load_checkpoint

CHECKPOINT = ROOT / "models" / "best_mrl_cnn.pth"

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Cognitive Twin | AI Eye Analysis",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 30px;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: white;
        margin-bottom: 25px;
    }
    .hero h1 { color: white; font-size: 38px; margin-bottom: 5px; }
    .hero p { color: #d9eaf2; font-size: 16px; }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #e5eaf0;
        text-align: center;
    }
    .metric-value { font-size: 27px; font-weight: 700; color: #176b87; }
    .metric-label { color: #64748b; font-size: 13px; }
    .result-card {
        padding: 25px;
        border-radius: 15px;
        background: white;
        border: 1px solid #e5eaf0;
        text-align: center;
    }
    .footer { text-align: center; color: #64748b; font-size: 13px; padding-top: 25px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_trained_model():
    device = torch.device("cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model, checkpoint = load_checkpoint(CHECKPOINT, device=device)
    model.eval()
    return model, checkpoint, device


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("👁️ Cognitive Twin")
    st.caption("Project Navigation")
    page = st.radio("Navigate", ["Dashboard", "About Project", "Model Information"])
    st.divider()
    st.markdown("### Model Status")
    if CHECKPOINT.exists():
        st.success("Trained model available")
    else:
        st.error("Model checkpoint missing")
    st.caption("Version: MRL CNN")
    st.caption("Framework: PyTorch")
    st.caption("Execution: CPU")


# ---------------- CHECKPOINT ----------------
if not CHECKPOINT.exists():
    st.error(f"Model checkpoint not found: {CHECKPOINT}")
    st.stop()

try:
    model, checkpoint, device = load_trained_model()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

image_size = checkpoint.get("image_size", 128)
class_names = checkpoint.get("class_names", ["closed", "open"])

# Session-only prediction history and current result.
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_uploaded_image" not in st.session_state:
    st.session_state["last_uploaded_image"] = None
if "prediction" not in st.session_state:
    st.session_state["prediction"] = None


# ---------------- DASHBOARD ----------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
            <h1>COGNITIVE TWIN</h1>
            <p>AI-Powered Visual Eye-State Estimation Using Deep Learning</p>
            <p>Upload an eye image and analyze its visual state using a trained CNN.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "88.00%", "Test Accuracy"),
        (c2, "93.55%", "ROC-AUC"),
        (c3, "SmallCNN", "Architecture"),
        (c4, "128 × 128", "Input Size"),
    ]
    for column, value, label in cards:
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.divider()
    st.subheader("🔍 Eye State Prediction")
    st.warning(
        "Image compatibility: This model was trained on infrared MRL eye images. "
        "Upload a cropped eye region from a similar infrared image. Full-face RGB "
        "photographs and ordinary webcam images are outside the model's validated input domain."
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        uploaded_file = st.file_uploader(
            "Upload an eye image",
            type=["png", "jpg", "jpeg"],
            key="eye_image_uploader",
        )

        image = None
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_id = hashlib.sha256(image_bytes).hexdigest()

            # Remove the previous result when a different file is selected.
            if st.session_state["last_uploaded_image"] != image_id:
                st.session_state["prediction"] = None
                st.session_state["last_uploaded_image"] = image_id

            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Eye Image", use_container_width=True)
            except Exception as error:
                st.error(f"Could not read the uploaded image: {error}")

    with right:
        st.markdown("### Analysis")

        if uploaded_file is None:
            st.markdown(
                """
                <div class="result-card">
                    <h3>Waiting for image</h3>
                    <p>Upload an eye image to begin prediction.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif image is not None:
            st.write("Image successfully uploaded.")
            predict_button = st.button(
                "🚀 Analyze Eye State",
                type="primary",
                use_container_width=True,
            )

            if predict_button:
                transform = transforms.Compose(
                    [
                        transforms.Resize((image_size, image_size)),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],
                        ),
                    ]
                )
                image_tensor = transform(image).unsqueeze(0)

                with st.spinner("CNN model is analyzing the image..."):
                    with torch.no_grad():
                        logits = model(image_tensor.to(device))
                        probabilities = torch.softmax(logits, dim=1)[0]
                        predicted_index = probabilities.argmax().item()
                        confidence = probabilities[predicted_index].item()

                predicted_class = class_names[predicted_index].lower()
                prediction_result = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities.cpu().tolist(),
                }
                st.session_state["prediction"] = prediction_result
                st.session_state["prediction_history"].append(
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Image": uploaded_file.name,
                        "Predicted State": predicted_class.upper(),
                        "Confidence": f"{confidence * 100:.2f}%",
                    }
                )

            # Display the current prediction, if one exists for this image.
            result = st.session_state.get("prediction")
            if result is not None:
                predicted_class = result["class"]
                confidence = result["confidence"]
                st.divider()
                if predicted_class == "open":
                    st.success("👁️ Predicted Eye State: OPEN")
                else:
                    st.warning("Predicted Eye State: CLOSED")
                st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")
                st.markdown("#### Class Probability")
                for index, name in enumerate(class_names):
                    probability = result["probabilities"][index]
                    st.write(f"{name.capitalize()}: {probability * 100:.2f}%")
                    st.progress(probability)
                st.caption(
                    "Confidence represents the model's predicted class probability, "
                    "not a guarantee of correctness."
                )

    # Prediction history appears below the two-column prediction area.
    st.divider()
    st.subheader("Prediction History")
    history = st.session_state["prediction_history"]
    if history:
        st.write(f"Total predictions: {len(history)}")
        st.dataframe(history, use_container_width=True, hide_index=True)
        if st.button("Clear Prediction History"):
            st.session_state["prediction_history"] = []
            st.rerun()
    else:
        st.info("No predictions have been recorded yet.")


# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":
    st.title("About Cognitive Twin")
    st.write(
        """
        Cognitive Twin is a lightweight image-based framework for visual alertness
        state estimation using deep learning.

        The current implementation uses a Convolutional Neural Network to classify
        static eye images into two categories: Open and Closed.
        """
    )
    st.subheader("Project Objectives")
    st.markdown(
        """
        - Classify eye images into Open and Closed states.
        - Apply CNN-based image classification.
        - Evaluate the model using standard classification metrics.
        - Provide an interactive image-upload interface.
        """
    )
    st.subheader("Dataset")
    st.write(
        "The model uses the MRL Eye Dataset, containing infrared eye images. "
        "The prepared experimental dataset contains 6,000 images."
    )
    st.subheader("Important Limitation")
    st.warning(
        "A static eye image cannot establish actual fatigue or drowsiness. "
        "The system provides only a visual eye-state classification."
    )


# ---------------- MODEL INFORMATION ----------------
elif page == "Model Information":
    st.title("Model Information")
    st.write("Technical details of the trained CNN model.")
    details = {
        "Architecture": "SmallCNN",
        "Dataset": "MRL Eye Dataset",
        "Input image size": f"{image_size} × {image_size}",
        "Classes": ", ".join(class_names),
        "Best training epoch": checkpoint.get("best_epoch", "Unknown"),
        "Device": "CPU",
        "Checkpoint": "best_mrl_cnn.pth",
    }
    for label, value in details.items():
        st.write(f"**{label}:** {value}")
    st.divider()
    st.subheader("Test Performance")
    a, b, c = st.columns(3)
    a.metric("Accuracy", "88.00%")
    b.metric("Balanced Accuracy", "88.00%")
    c.metric("ROC-AUC", "93.55%")


# ---------------- FOOTER ----------------
st.markdown(
    """
    <div class="footer">
        Cognitive Twin | MRL Eye Dataset | SmallCNN<br>
        Master of Science in Computer Science
    </div>
    """,
    unsafe_allow_html=True,
)
