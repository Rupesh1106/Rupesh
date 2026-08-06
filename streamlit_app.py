import os
import sys
import tempfile
import time
import json
from collections import deque

import cv2
import torch
import numpy as np
import pandas as pd
import streamlit as st

import config
from model import load_trained_model, GradCAMVideoMAE
from inference import ActionPredictor
from preprocessing import get_image_processor, read_video_frames, preprocess_frames
from utils import create_label_mapping

# Page config
st.set_page_config(
    page_title="Action Recognition",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom dark CSS
DARK_CSS = """
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #30363d;
        margin: 5px 0;
    }
    .metric-value { font-size: 24px; font-weight: bold; color: #58a6ff; }
    .metric-label { font-size: 14px; color: #8b949e; }
    .prediction-bar {
        background: #21262d;
        border-radius: 5px;
        padding: 8px 12px;
        margin: 4px 0;
    }
    .confidence-fill {
        height: 6px;
        border-radius: 3px;
        background: linear-gradient(90deg, #238636, #58a6ff);
    }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model_cached():
    """Load model with Streamlit caching."""
    ucf_dir = os.path.join(config.DATASET_PATH, "UCF-101")
    label2id, id2label = create_label_mapping(ucf_dir, config.SELECTED_CLASSES)
    num_labels = len(label2id)
    if num_labels == 0:
        raise ValueError("No classes found. Ensure dataset is downloaded.")

    model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    predictor = ActionPredictor(model_path, num_labels, id2label)
    return predictor, id2label


def render_sidebar():
    """Render sidebar with settings."""
    st.sidebar.title("⚙️ Settings")
    settings = {}

    checkpoints = []
    if os.path.exists(config.CHECKPOINT_DIR):
        checkpoints = [f for f in os.listdir(config.CHECKPOINT_DIR) if f.endswith('.pth')]

    settings["checkpoint"] = st.sidebar.selectbox("Model Checkpoint", checkpoints) if checkpoints else None
    settings["threshold"] = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.3)
    settings["top_k"] = st.sidebar.slider("Top-K Predictions", 1, 10, 5)

    return settings


def render_home():
    """Home page with project overview."""
    st.title("🎬 Real-Time Action Recognition")
    st.markdown("### VideoMAE-powered human action recognition system")

    col1, col2, col3 = st.columns(3)

    ucf_dir = os.path.join(config.DATASET_PATH, "UCF-101")
    num_classes = len([d for d in os.listdir(ucf_dir) if os.path.isdir(os.path.join(ucf_dir, d))]) if os.path.exists(ucf_dir) else "N/A"

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Model Architecture</div>
            <div class="metric-value">VideoMAE</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Training Dataset</div>
            <div class="metric-value">UCF101</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Classes</div>
            <div class="metric-value">{num_classes}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("Welcome to the Action Recognition system. Navigate using the tabs above to upload videos, use your webcam, or view training results.")


def render_video_upload(predictor: ActionPredictor, id2label: dict, settings: dict):
    """Video upload and prediction page."""
    st.title("📹 Video Upload")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded.read())
        tfile.close()

        st.video(tfile.name)

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔍 Analyze", use_container_width=True):
                with st.spinner("Analyzing video..."):
                    result = predictor.predict_video(tfile.name)

                    # Save to history
                    st.session_state.history.append({
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "video": uploaded.name,
                        "prediction": result["predicted_class"],
                        "confidence": f"{result['confidence'] * 100:.1f}%"
                    })

                    st.markdown(f"### Predicted Action: **{result['predicted_class']}**")
                    st.progress(result['confidence'])
                    st.write(f"Confidence: **{result['confidence'] * 100:.2f}%** | "
                             f"Inference time: **{result.get('inference_time_ms', 0):.1f}ms**")

                    st.markdown("#### Top Predictions")
                    top_k = min(settings["top_k"], len(result.get("top5", [])))
                    for cls, prob in result.get("top5", [])[:top_k]:
                        st.markdown(f"""
                        <div class="prediction-bar">
                            <div style="display: flex; justify-content: space-between;">
                                <span>{cls}</span>
                                <span>{prob * 100:.1f}%</span>
                            </div>
                            <div style="width: 100%; background-color: #30363d; border-radius: 3px; margin-top: 4px;">
                                <div class="confidence-fill" style="width: {prob * 100}%"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

        with col2:
            if st.button("🎞️ Process with Overlay", use_container_width=True):
                with st.spinner("Processing video with overlay..."):
                    output_path = os.path.join(config.OUTPUT_DIR, f"processed_{uploaded.name}")
                    predictor.process_video_with_overlay(tfile.name, output_path)
                    st.success("Video processed!")
                    if os.path.exists(output_path):
                        with open(output_path, "rb") as f:
                            st.download_button("📥 Download Processed Video", f,
                                               file_name=f"processed_{uploaded.name}")


def render_webcam(predictor: ActionPredictor, id2label: dict, settings: dict):
    """Webcam real-time recognition page."""
    st.title("📷 Webcam Recognition")

    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
        import av

        class ActionVideoProcessor(VideoProcessorBase):
            def __init__(self):
                self.buffer = deque(maxlen=config.NUM_FRAMES)
                self.prediction = "Waiting for frames..."
                self.confidence = 0.0
                self.processor = get_image_processor()

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb_img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
                self.buffer.append(resized)

                if len(self.buffer) == config.NUM_FRAMES:
                    try:
                        inputs = self.processor(list(self.buffer), return_tensors="pt")
                        inputs = {k: v.to(config.DEVICE) for k, v in inputs.items()}
                        with torch.no_grad():
                            outputs = predictor.model(**inputs)
                            probs = torch.nn.functional.softmax(outputs.logits[0], dim=-1)
                            pred_idx = torch.argmax(probs).item()
                            self.prediction = id2label.get(pred_idx, "Unknown")
                            self.confidence = probs[pred_idx].item()
                    except Exception:
                        pass

                text = f"{self.prediction} ({self.confidence * 100:.1f}%)"
                cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

        webrtc_streamer(
            key="action-recognition",
            video_processor_factory=ActionVideoProcessor,
            media_stream_constraints={"video": True, "audio": False}
        )
    except ImportError:
        st.warning("streamlit-webrtc is not installed. Install it with: `pip install streamlit-webrtc`")


def render_results():
    """Display training/evaluation results."""
    st.title("📊 Results")

    eval_file = os.path.join(config.OUTPUT_DIR, "evaluation_results.csv")
    if os.path.exists(eval_file):
        st.subheader("Evaluation Metrics")
        df = pd.read_csv(eval_file)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No evaluation results found. Run `python evaluate.py` first.")

    if os.path.exists(config.FIGURE_DIR):
        st.subheader("Visualizations")
        figs = [f for f in os.listdir(config.FIGURE_DIR) if f.endswith(('.png', '.jpg'))]
        if figs:
            cols = st.columns(2)
            for i, fig in enumerate(figs):
                with cols[i % 2]:
                    st.image(os.path.join(config.FIGURE_DIR, fig), caption=fig, use_container_width=True)
        else:
            st.info("No figures found. Train the model first.")


def render_gradcam(predictor: ActionPredictor, id2label: dict):
    """Grad-CAM visualization page."""
    st.title("🔍 Grad-CAM Visualization")
    uploaded = st.file_uploader("Upload video for Grad-CAM", type=["mp4", "avi", "mov"], key="gradcam")

    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded.read())
        tfile.close()

        if st.button("Generate Visualization"):
            with st.spinner("Running Grad-CAM..."):
                frames = read_video_frames(tfile.name, num_frames=config.NUM_FRAMES)
                try:
                    gradcam = GradCAMVideoMAE(predictor.model)
                    processor = get_image_processor()
                    inputs = processor(frames, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(config.DEVICE)

                    heatmaps, pred_class = gradcam.generate(pixel_values)
                    overlaid = gradcam.visualize(frames, heatmaps)

                    st.success(f"Predicted class: **{id2label.get(pred_class, pred_class)}**")

                    cols = st.columns(4)
                    for i, frame in enumerate(overlaid[:8]):
                        with cols[i % 4]:
                            st.image(frame, caption=f"Frame {i}", use_container_width=True)
                except Exception as e:
                    st.error(f"Error generating Grad-CAM: {e}")


def render_history():
    """Prediction history page."""
    st.title("📜 Prediction History")

    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Export History to CSV",
            csv,
            "prediction_history.csv",
            "text/csv"
        )
    else:
        st.info("No predictions made yet in this session.")


def main():
    if "history" not in st.session_state:
        st.session_state.history = []

    settings = render_sidebar()

    tabs = st.tabs(["🏠 Home", "📹 Upload", "📷 Webcam", "📊 Results", "🔍 Grad-CAM", "📜 History"])

    try:
        predictor, id2label = load_model_cached()
    except Exception as e:
        predictor, id2label = None, None
        st.sidebar.warning(f"Model not loaded: {e}")

    with tabs[0]:
        render_home()
    with tabs[1]:
        if predictor:
            render_video_upload(predictor, id2label, settings)
        else:
            st.warning("No trained model found. Train a model first with `python train.py`.")
    with tabs[2]:
        if predictor:
            render_webcam(predictor, id2label, settings)
        else:
            st.warning("No trained model found.")
    with tabs[3]:
        render_results()
    with tabs[4]:
        if predictor:
            render_gradcam(predictor, id2label)
        else:
            st.warning("No trained model found.")
    with tabs[5]:
        render_history()


if __name__ == "__main__":
    main()
