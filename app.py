"""
BeachGuard — Beach Litter Detection System
Professional Environmental AI Web Interface
Built with Streamlit & Ultralytics YOLOv8 for Local GPU-Accelerated Marine Debris Detection.
"""

import os
import sys
import json
import time
import tempfile
import uuid
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from predict import process_video

# Ensure UTF-8 on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
APP_TITLE = "BeachGuard — Beach Litter Detection System"
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "best.pt"
DATASET_YAML = BASE_DIR / "dataset.yaml"
TEST_SAMPLES_DIR = BASE_DIR / "test_samples"
RESULTS_DIR = BASE_DIR / "results"
EVAL_DIR = RESULTS_DIR / "evaluation" / "benchmark"
TRAIN_DIR = RESULTS_DIR / "training"
WEB_PRED_DIR = RESULTS_DIR / "web_predictions"
WEB_VIDEO_DIR = RESULTS_DIR / "web_videos"
DEMO_VIDEO_DIR = BASE_DIR / "demo_videos"
DEMO_ORIGINAL_DIR = DEMO_VIDEO_DIR / "original"
DEMO_PROCESSED_DIR = DEMO_VIDEO_DIR / "processed"
HISTORY_FILE = WEB_PRED_DIR / "history.json"

# Ensure web predictions directory exists
WEB_PRED_DIR.mkdir(parents=True, exist_ok=True)
WEB_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

# Actual 7 Classes from dataset.yaml
CLASS_NAMES = [
    "bottle",
    "can",
    "plastic_bag",
    "plastic_container",
    "styrofoam",
    "carton",
    "other_litter",
]

CLASS_ICONS = {
    "bottle": "🍾",
    "can": "🥫",
    "plastic_bag": "🛍️",
    "plastic_container": "🥡",
    "styrofoam": "📦",
    "carton": "🧃",
    "other_litter": "🗑️",
}

# -----------------------------------------------------------------------------
# Streamlit Page Config & Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Ocean & Coastal Styling
CUSTOM_CSS = """
<style>
    /* Global Font & Color Palette */
    :root {
        --ocean-deep: #0a2540;
        --ocean-blue: #0f4c81;
        --turquoise: #00a896;
        --aqua: #02c39a;
        --sand-light: #fefae0;
        --sand-accent: #e9d8a6;
        --bg-soft: #f8fafc;
        --text-dark: #1e293b;
    }

    .main {
        background-color: #f8fafc;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0a2540 0%, #0f4c81 50%, #00a896 100%);
        color: white;
        padding: 2.2rem 2.4rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 76, 129, 0.25);
    }
    .hero-banner h1 {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        color: #ffffff !important;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        font-size: 1.05rem;
        margin-top: 0.6rem;
        margin-bottom: 0;
        opacity: 0.92;
        color: #e2e8f0;
    }

    /* Badge Tags */
    .status-badge {
        display: inline-flex;
        align-items: center;
        background-color: rgba(2, 195, 154, 0.18);
        color: #02c39a;
        padding: 0.35rem 0.8rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid rgba(2, 195, 154, 0.35);
        margin-right: 0.5rem;
    }

    .badge-gpu {
        background-color: rgba(118, 185, 0, 0.15);
        color: #76b900;
        border-color: rgba(118, 185, 0, 0.35);
    }

    /* Metric Cards */
    .metric-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.4rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
        border-color: #00a896;
    }
    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        font-weight: 700;
        color: #64748b;
        letter-spacing: 0.5px;
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #0a2540;
        margin-bottom: 0.3rem;
    }
    .metric-desc {
        font-size: 0.85rem;
        color: #64748b;
        margin: 0;
    }

    /* Category Pill */
    .cat-pill {
        display: inline-block;
        background-color: #e2e8f0;
        color: #334155;
        padding: 0.3rem 0.75rem;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.25rem 0.25rem 0.25rem 0;
    }

    /* Results Card */
    .detection-summary-box {
        background: #ffffff;
        border-radius: 14px;
        border: 1px solid #cbd5e1;
        padding: 1.5rem;
        margin-top: 1.5rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
    }

    /* Sidebar Logo */
    .sidebar-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 1px solid #e2e8f0;
        margin-bottom: 1.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Cached Model Loader & Helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8 Beach Litter Detection Model...")
def load_trained_model(weights_path: str):
    """Load and cache the trained Ultralytics YOLO model."""
    w_path = Path(weights_path)
    if not w_path.is_file():
        return None, f"Model weights not found at: {w_path}"

    try:
        from ultralytics import YOLO
        import torch

        model = YOLO(str(w_path))
        device_name = "CUDA (GPU: " + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
        return model, device_name
    except Exception as e:
        return None, str(e)


def get_hardware_info():
    """Inspect local hardware and PyTorch CUDA state."""
    info = {
        "python": sys.version.split()[0],
        "torch": "Not Installed",
        "cuda_available": False,
        "gpu_name": "CPU Only",
        "vram_gb": 0.0,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            total_bytes = torch.cuda.get_device_properties(0).total_memory
            info["vram_gb"] = round(total_bytes / (1024**3), 2)
    except Exception:
        pass
    return info


def load_history():
    """Load detection history records from history.json."""
    if not HISTORY_FILE.is_file():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history_record(record: dict):
    """Append a new detection record to history.json."""
    records = load_history()
    records.insert(0, record)  # Newest first
    # Keep up to 100 historical items to prevent bloating
    records = records[:100]
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.warning(f"Failed to persist history: {e}")


def clear_history():
    """Delete history records and associated web prediction images."""
    if HISTORY_FILE.exists():
        try:
            HISTORY_FILE.unlink()
        except Exception:
            pass
    # Clean images in web_predictions folder
    for p in WEB_PRED_DIR.glob("*.jpg"):
        try:
            p.unlink()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-header">
                <h2 style="color: #0f4c81; margin:0; font-size:1.5rem; font-weight:800;">🏖️ BeachGuard</h2>
                <p style="color: #64748b; margin:0.2rem 0 0; font-size:0.85rem;">Marine Litter Detection AI</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Initialize session state for navigation
        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Dashboard"

        pages = [
            "Dashboard",
            "Detect Litter",
            "Detection History",
            "Model Evaluation",
            "About the Project",
        ]

        icons = {
            "Dashboard": "📊",
            "Detect Litter": "🔍",
            "Detection History": "📜",
            "Model Evaluation": "📈",
            "About the Project": "🎓",
        }

        # Page selection
        current_index = pages.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in pages else 0
        selected_page = st.radio(
            "Navigation Menu",
            pages,
            index=current_index,
            format_func=lambda p: f"{icons.get(p, '•')} {p}",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected_page

        st.markdown("---")

        # Hardware & Model Status
        hw = get_hardware_info()
        st.markdown("### 🖥️ Local Hardware")
        if hw["cuda_available"]:
            st.markdown(
                f"""
                <span class="status-badge badge-gpu">⚡ CUDA Enabled</span><br>
                <div style="font-size:0.85rem; color:#475569; margin-top:0.4rem;">
                    <b>GPU:</b> {hw['gpu_name']}<br>
                    <b>VRAM:</b> {hw['vram_gb']} GB Dedicated<br>
                    <b>PyTorch:</b> {hw['torch']}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info(f"Running on CPU • PyTorch {hw['torch']}")

        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size:0.8rem; color:#94a3b8; text-align:center;">
                BeachGuard v1.0 • Academic Edition<br>
                University Project Defense
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# PAGE 1: Dashboard
# -----------------------------------------------------------------------------
def render_dashboard():
    # Hero Section
    st.markdown(
        """
        <div class="hero-banner">
            <span class="status-badge" style="background:rgba(255,255,255,0.15); color:white; border-color:rgba(255,255,255,0.3);">
                🏖️ Environmental Deep Learning System
            </span>
            <h1>BeachGuard — Coastal Debris Detection</h1>
            <p>Automated localization and multi-class classification of marine litter from digital imagery using YOLOv8 neural networks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action Banner
    col_act1, col_act2 = st.columns([2, 1])
    with col_act1:
        st.markdown(
            """
            ### 🎯 Ready to inspect a beach photo?
            Upload any coastal photograph or choose one of our verified test samples to detect debris in real time with the fine-tuned model.
            """
        )
    with col_act2:
        st.write("")
        if st.button("🚀 Start Litter Detection", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Detect Litter"
            st.rerun()

    st.markdown("---")

    # Verified Metrics Cards
    st.markdown("### 📌 Verified Project Metrics & Scope")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Annotated Dataset</div>
                <div class="metric-value">1,500</div>
                <div class="metric-desc">Real beach photos strictly partitioned (70% train / 20% val / 10% test).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Ground-Truth Objects</div>
                <div class="metric-value">4,784</div>
                <div class="metric-desc">Manually labeled bounding box instances across shoreline environments.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Target Categories</div>
                <div class="metric-value">7 Classes</div>
                <div class="metric-desc">Plastic bottles, cans, bags, cartons, styrofoam, containers, other debris.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Inference Speed</div>
                <div class="metric-value">6.5 ms</div>
                <div class="metric-desc">Ultra-fast forward pass on NVIDIA RTX 3050 (~150 FPS throughput).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Model & Architecture Status
    col_status, col_classes = st.columns([1, 1])

    with col_status:
        st.markdown("### 🧠 Model Architecture & Weights")
        weights_exist = DEFAULT_WEIGHTS.is_file()
        weights_size_mb = (
            round(DEFAULT_WEIGHTS.stat().st_size / (1024 * 1024), 2) if weights_exist else 0
        )

        st.markdown(
            f"""
            <div style="background:white; border:1px solid #e2e8f0; border-radius:12px; padding:1.2rem;">
                <p><b>Model Architecture:</b> Ultralytics YOLOv8 Nano (Single-Stage Detector)</p>
                <p><b>Parameters:</b> 3.1 Million Weights (8.6 GFLOPs)</p>
                <p><b>Fine-Tuned Checkpoint:</b> <code>models/best.pt</code> ({weights_size_mb} MB)</p>
                <p><b>Weights Status:</b> {'<span style="color:#02c39a; font-weight:700;">✅ Loaded & Ready</span>' if weights_exist else '<span style="color:#ef4444; font-weight:700;">❌ Missing best.pt</span>'}</p>
                <p><b>Hardware Acceleration:</b> Local PyTorch CUDA (NVIDIA GeForce RTX 3050 6GB)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_classes:
        st.markdown("### 🏷️ Target Litter Categories")
        st.markdown(
            """
            The neural network is trained to detect and localize the following 7 coastal marine debris classes:
            """
        )
        pills_html = "".join(
            [
                f'<span class="cat-pill">{CLASS_ICONS.get(c, "•")} <b>{c.replace("_", " ").title()}</b></span>'
                for c in CLASS_NAMES
            ]
        )
        st.markdown(f'<div style="margin-top:0.8rem;">{pills_html}</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div style="background:#f1f5f9; border-left:4px solid #00a896; padding:0.8rem 1rem; border-radius:4px; margin-top:1.2rem; font-size:0.9rem; color:#334155;">
                💡 <b>University Defense Tip:</b> Bottle and can detection achieve the highest recall due to distinctive geometric profiles, while flexible plastic bags exhibit high confidence on sand.
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# PAGE 2: Detect Litter
# -----------------------------------------------------------------------------
def render_image_detection():
    st.markdown(
        """
        <div style="margin-bottom:1.5rem;">
            <h1 style="color:#0f4c81; font-weight:800; margin:0;">🔍 Detect Coastal Litter</h1>
            <p style="color:#64748b; margin-top:0.3rem;">Run the fine-tuned YOLOv8 deep learning model on beach photos to locate and classify marine debris.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check model weights
    if not DEFAULT_WEIGHTS.is_file():
        st.error(
            f"❌ Model weights not found at `{DEFAULT_WEIGHTS}`. Please ensure `models/best.pt` exists."
        )
        return

    model, device_str = load_trained_model(str(DEFAULT_WEIGHTS))
    if model is None:
        st.error(f"❌ Failed to load YOLO model: {device_str}")
        return

    # Image Input Selection
    col_input_mode, col_settings = st.columns([2, 1])

    with col_settings:
        st.markdown("#### ⚙️ Inference Controls")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Minimum prediction confidence required to display a bounding box. Default is 0.25 (25%).",
        )
        st.caption(f"Currently filtering detections with confidence ≥ **{conf_threshold*100:.0f}%**.")

    with col_input_mode:
        input_choice = st.radio(
            "Select Image Source:",
            ["Choose from Verified Test Samples", "Upload Your Own Image"],
            horizontal=True,
        )

    input_image = None
    input_filename = ""

    if input_choice == "Choose from Verified Test Samples":
        sample_files = list(TEST_SAMPLES_DIR.glob("*.*"))
        valid_samples = [
            f for f in sample_files if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
        ]

        if not valid_samples:
            st.warning("No sample images found in `test_samples/` folder.")
        else:
            sample_names = [f.name for f in valid_samples]
            selected_name = st.selectbox(
                "Select a sample image from the test set:",
                sample_names,
                index=0,
            )
            sample_path = TEST_SAMPLES_DIR / selected_name
            try:
                input_image = Image.open(sample_path)
                input_filename = selected_name
            except Exception as e:
                st.error(f"Error opening sample image: {e}")

    else:
        uploaded_file = st.file_uploader(
            "Upload a beach photograph (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="High-resolution coastal photos taken from walking or drone perspectives work best.",
        )
        if uploaded_file is not None:
            try:
                input_image = Image.open(uploaded_file)
                input_filename = uploaded_file.name
            except Exception as e:
                st.error(f"Invalid image file: {e}")

    # Action / Preview Section
    if input_image is not None:
        st.markdown("---")

        # Two columns: Original Image vs Run Button
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("#### 📷 Original Input Photo")
            st.image(input_image, use_container_width=True, caption=f"Source: {input_filename}")

        with col_img2:
            st.markdown("#### 🎯 Model Inference")
            st.write(
                f"Ready to process image using **{device_str}** with confidence threshold **{conf_threshold:.2f}**."
            )
            run_btn = st.button("🚀 Run Litter Detection", type="primary", use_container_width=True)

            if run_btn:
                with st.spinner("Analyzing pixels with YOLOv8 neural network..."):
                    start_time = time.time()

                    # Convert PIL Image to RGB numpy array
                    img_rgb = np.array(input_image.convert("RGB"))
                    # Convert to BGR for OpenCV / YOLO input
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

                    # Execute prediction
                    results = model.predict(
                        source=img_bgr,
                        conf=conf_threshold,
                        verbose=False,
                    )
                    inference_ms = round((time.time() - start_time) * 1000, 1)

                    result = results[0]
                    boxes = result.boxes
                    num_detections = len(boxes)

                    # Generate annotated image
                    annotated_bgr = result.plot()
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    annotated_pil = Image.fromarray(annotated_rgb)

                    # Save result with a unique filename
                    unique_id = uuid.uuid4().hex[:6]
                    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_filename = f"pred_{timestamp_str}_{unique_id}_{Path(input_filename).stem}.jpg"
                    out_path = WEB_PRED_DIR / out_filename
                    annotated_pil.save(out_path, format="JPEG", quality=95)

                    # Extract detection details
                    detection_items = []
                    class_counts = {}

                    for b in boxes:
                        cls_id = int(b.cls[0].item())
                        cls_name = result.names.get(cls_id, f"Class {cls_id}")
                        conf_score = float(b.conf[0].item())
                        xyxy = [round(float(c), 1) for c in b.xyxy[0].tolist()]

                        detection_items.append(
                            {
                                "class": cls_name,
                                "confidence": round(conf_score, 3),
                                "confidence_pct": f"{conf_score * 100:.1f}%",
                                "bbox": xyxy,
                            }
                        )
                        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                    # Save to local history
                    history_record = {
                        "id": unique_id,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "original_filename": input_filename,
                        "annotated_filename": out_filename,
                        "image_path": str(out_path),
                        "num_detections": num_detections,
                        "confidence_threshold": conf_threshold,
                        "inference_time_ms": inference_ms,
                        "class_counts": class_counts,
                        "detections": detection_items,
                    }
                    save_history_record(history_record)

                    # Save result to session state to persist display across re-renders
                    st.session_state["latest_result"] = {
                        "annotated_image": annotated_pil,
                        "out_path": str(out_path),
                        "out_filename": out_filename,
                        "num_detections": num_detections,
                        "inference_ms": inference_ms,
                        "class_counts": class_counts,
                        "detections": detection_items,
                        "conf_threshold": conf_threshold,
                    }

        # Display Detection Results if available in session state
        if "latest_result" in st.session_state:
            res = st.session_state["latest_result"]
            st.markdown("---")
            st.markdown("### 🏆 Detection Results & Analysis")

            col_res_img, col_res_info = st.columns([1.1, 0.9])

            with col_res_img:
                st.image(
                    res["annotated_image"],
                    caption=f"Annotated Output (Saved as: {res['out_filename']})",
                    use_container_width=True,
                )

                # Download button
                with open(res["out_path"], "rb") as f:
                    btn = st.download_button(
                        label="💾 Download Annotated Image",
                        data=f,
                        file_name=res["out_filename"],
                        mime="image/jpeg",
                        type="primary",
                        use_container_width=True,
                    )

            with col_res_info:
                if res["num_detections"] == 0:
                    st.markdown(
                        f"""
                        <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:12px; padding:1.2rem; color:#991b1b;">
                            <h4 style="margin:0 0 0.5rem 0;">ℹ️ No Debris Detected</h4>
                            <p style="margin:0; font-size:0.95rem;">
                                No waste objects were detected with confidence above <b>{res['conf_threshold']*100:.0f}%</b>.
                            </p>
                            <ul style="margin-top:0.5rem; font-size:0.9rem;">
                                <li>The beach area in this photograph appears clean.</li>
                                <li>Litter items may be distant, occluded by sand, or blurry.</li>
                                <li>Try lowering the confidence slider (e.g., to 15%) above.</li>
                            </ul>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div style="background:#ecfdf5; border:1px solid #a7f3d0; border-radius:12px; padding:1.2rem; color:#065f46;">
                            <h3 style="margin:0; font-size:1.4rem;">🎯 Found {res['num_detections']} Litter Item(s)</h3>
                            <p style="margin:0.3rem 0 0; font-size:0.9rem; opacity:0.9;">
                                Inference completed in <b>{res['inference_ms']} ms</b> on {device_str}.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("#### 📊 Detections Breakdown")
                    # Category count pills
                    pills = ""
                    for cls_name, count in res["class_counts"].items():
                        icon = CLASS_ICONS.get(cls_name, "🗑️")
                        pills += f'<span class="cat-pill" style="background:#e0f2fe; color:#0369a1;">{icon} <b>{cls_name.replace("_", " ").title()}</b>: {count}</span>'
                    st.markdown(pills, unsafe_allow_html=True)

                    # Detailed detections dataframe
                    st.markdown("#### 📋 Detailed Detections Table")
                    df_dets = pd.DataFrame(res["detections"])
                    if not df_dets.empty:
                        df_display = df_dets[["class", "confidence_pct", "bbox"]].rename(
                            columns={
                                "class": "Category",
                                "confidence_pct": "Confidence",
                                "bbox": "Bounding Box [x1, y1, x2, y2]",
                            }
                        )
                        st.dataframe(df_display, use_container_width=True, hide_index=True)


def render_video_detection():
    st.markdown("### 🎞️ Video Detection")
    st.caption(
        "Upload an MP4, AVI, or MOV video. Each frame is analyzed with the trained "
        "model and the annotated result is saved as a browser-compatible H.264 MP4."
    )

    if not DEFAULT_WEIGHTS.is_file():
        st.error(f"Model weights not found at `{DEFAULT_WEIGHTS}`.")
        return

    model, device_str = load_trained_model(str(DEFAULT_WEIGHTS))
    if model is None:
        st.error(f"Failed to load YOLO model: {device_str}")
        return

    col_upload, col_settings = st.columns([2, 1])
    with col_upload:
        uploaded_video = st.file_uploader(
            "Upload a video",
            type=["mp4", "avi", "mov"],
            help="Supported formats: MP4, AVI, and MOV.",
            key="video_detection_upload",
        )
    with col_settings:
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            key="video_confidence_threshold",
        )
        st.caption(f"Detection confidence: **{confidence:.2f}** • {device_str}")

    if uploaded_video is None:
        return

    if st.button("🚀 Run Video Detection", type="primary", key="run_video_detection"):
        progress = st.progress(0.0, text="Preparing video...")
        temporary_upload = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f"{Path(uploaded_video.name).stem}_",
                suffix=Path(uploaded_video.name).suffix,
                delete=False,
            ) as temp_file:
                temp_file.write(uploaded_video.getbuffer())
                temporary_upload = Path(temp_file.name)

            def update_progress(current_frame, total_frames):
                fraction = min(current_frame / total_frames, 1.0) if total_frames else 0.0
                total_text = str(total_frames) if total_frames else "unknown"
                progress.progress(
                    fraction,
                    text=f"Processing frame {current_frame} of {total_text}...",
                )

            output_path, summary = process_video(
                str(temporary_upload),
                output_dir=str(WEB_VIDEO_DIR),
                weights_path=str(DEFAULT_WEIGHTS),
                confidence=confidence,
                model=model,
                progress_callback=update_progress,
            )
            progress.progress(1.0, text="Video detection complete.")
            st.session_state["latest_video_result"] = {
                "source_name": uploaded_video.name,
                "source_size": uploaded_video.size,
                "confidence": confidence,
                "output_path": str(output_path),
                "summary": summary,
            }
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Video detection failed: {exc}")
        finally:
            if temporary_upload is not None:
                temporary_upload.unlink(missing_ok=True)

    video_result = st.session_state.get("latest_video_result")
    if (
        not video_result
        or video_result["source_name"] != uploaded_video.name
        or video_result["source_size"] != uploaded_video.size
        or video_result["confidence"] != confidence
    ):
        return

    output_path = Path(video_result["output_path"])
    if not output_path.is_file():
        st.error(f"Processed video is missing: {output_path}")
        return

    st.markdown("---")
    st.markdown("#### 🎬 Annotated Video")
    video_bytes = output_path.read_bytes()
    st.video(video_bytes, format="video/mp4")
    st.download_button(
        "⬇️ Download H.264 MP4",
        data=video_bytes,
        file_name=output_path.name,
        mime="video/mp4",
        key="download_detected_video",
    )

    summary = video_result["summary"]
    st.markdown(f"**Frames processed:** {summary['frames_processed']}")
    st.markdown(f"**Total detections:** {summary['total_detections']}")
    if summary["detections_per_class"]:
        class_rows = [
            {"Class": name.replace("_", " ").title(), "Detections": count}
            for name, count in sorted(summary["detections_per_class"].items())
        ]
        st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No litter was detected in this video.")


def render_detect_litter():
    image_tab, video_tab = st.tabs(["Image detection", "Video detection"])
    with image_tab:
        render_image_detection()
    with video_tab:
        render_video_detection()


# -----------------------------------------------------------------------------
# PAGE 3: Detection History
# -----------------------------------------------------------------------------
def render_history():
    st.markdown(
        """
        <div style="margin-bottom:1.5rem;">
            <h1 style="color:#0f4c81; font-weight:800; margin:0;">📜 Web Detection History</h1>
            <p style="color:#64748b; margin-top:0.3rem;">Log of previous image detections performed through this web interface.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = load_history()

    if not history:
        st.markdown(
            """
            <div style="background:white; border:2px dashed #cbd5e1; border-radius:16px; padding:3rem; text-align:center;">
                <div style="font-size:3rem; margin-bottom:1rem;">🏖️</div>
                <h3 style="color:#334155; margin:0;">No Detections Recorded Yet</h3>
                <p style="color:#64748b; margin-top:0.5rem;">
                    When you run detections in the <b>Detect Litter</b> page, records with annotated images, timestamps, and class summaries will appear here automatically.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Header controls
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.info(f"Displaying **{len(history)}** previous detection record(s) saved locally.")
    with col_h2:
        if st.button("🗑️ Clear History", use_container_width=True):
            clear_history()
            st.success("History cleared successfully!")
            st.rerun()

    st.markdown("---")

    # Render History items
    for item in history:
        img_path = Path(item.get("image_path", ""))
        with st.container():
            col_preview, col_meta = st.columns([1, 2])

            with col_preview:
                if img_path.is_file():
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.warning("Image file missing")

            with col_meta:
                st.markdown(f"### 🎯 {item.get('num_detections', 0)} Debris Item(s) Detected")
                st.markdown(
                    f"""
                    * **Timestamp:** `{item.get('timestamp', 'N/A')}`
                    * **Source File:** `{item.get('original_filename', 'N/A')}`
                    * **Confidence Threshold:** `{item.get('confidence_threshold', 0.25)}`
                    * **Inference Latency:** `{item.get('inference_time_ms', 'N/A')} ms`
                    """
                )

                # Class counts breakdown
                counts = item.get("class_counts", {})
                if counts:
                    pills = "".join(
                        [
                            f'<span class="cat-pill" style="background:#e0f2fe; color:#0369a1;">{CLASS_ICONS.get(c, "•")} <b>{c.replace("_", " ").title()}</b>: {n}</span>'
                            for c, n in counts.items()
                        ]
                    )
                    st.markdown(pills, unsafe_allow_html=True)

                # Download button for this historical image
                if img_path.is_file():
                    with open(img_path, "rb") as f:
                        st.download_button(
                            label=f"💾 Download ({img_path.name})",
                            data=f,
                            file_name=img_path.name,
                            mime="image/jpeg",
                            key=f"dl_{item.get('id', img_path.name)}",
                        )

            st.markdown("---")


# -----------------------------------------------------------------------------
# PAGE 4: Model Evaluation
# -----------------------------------------------------------------------------
def render_evaluation():
    st.markdown(
        """
        <div style="margin-bottom:1.5rem;">
            <h1 style="color:#0f4c81; font-weight:800; margin:0;">📈 Model Performance & Evaluation</h1>
            <p style="color:#64748b; margin-top:0.3rem;">Objective benchmarking on strictly independent test data (150 images, 521 ground-truth instances).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check for evaluation JSON
    eval_json_path = EVAL_DIR / "evaluation_metrics.json"
    if not eval_json_path.is_file():
        st.warning("Evaluation metrics JSON not found in `results/evaluation/benchmark/`.")
        return

    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    metrics = eval_data.get("metrics", {})
    precision = metrics.get("precision", 0.0)
    recall = metrics.get("recall", 0.0)
    map50 = metrics.get("mAP_50", 0.0)
    map50_95 = metrics.get("mAP_50_95", 0.0)

    # Overall Metrics Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Mean Precision (P)</div>
                <div class="metric-value">{precision*100:.2f}%</div>
                <div class="metric-desc">Percentage of predicted litter items that are real debris.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Mean Recall (R)</div>
                <div class="metric-value">{recall*100:.2f}%</div>
                <div class="metric-desc">Percentage of actual beach debris detected by the model.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">mAP @ 0.50 IoU</div>
                <div class="metric-value">{map50*100:.2f}%</div>
                <div class="metric-desc">Standard academic benchmark at 50% bounding box overlap.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">mAP @ 0.50–0.95</div>
                <div class="metric-value">{map50_95*100:.2f}%</div>
                <div class="metric-desc">Strict COCO-style multi-threshold average benchmark.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Per-class metrics and test-set support
    per_class = eval_data.get("per_class", {})
    if per_class:
        test_labels_dir = BASE_DIR / "data" / "test" / "labels"
        class_support = {name: 0 for name in CLASS_NAMES}
        if test_labels_dir.is_dir():
            for label_path in test_labels_dir.glob("*.txt"):
                with label_path.open("r", encoding="utf-8") as label_file:
                    for line in label_file:
                        fields = line.split()
                        if fields:
                            class_id = int(fields[0])
                            if 0 <= class_id < len(CLASS_NAMES):
                                class_support[CLASS_NAMES[class_id]] += 1

        df_rows = []
        for cls_name, vals in per_class.items():
            df_rows.append(
                {
                    "Category": cls_name.replace("_", " ").title(),
                    "Test instances": class_support.get(cls_name),
                    "Precision": f"{vals['precision'] * 100:.1f}%",
                    "Recall": f"{vals['recall'] * 100:.1f}%",
                    "mAP@50": f"{vals['mAP_50'] * 100:.1f}%",
                }
            )

        df_classes = pd.DataFrame(df_rows)
        st.markdown("### 📊 Per-Class Test Metrics")
        st.dataframe(
            df_classes[
                ["Category", "Test instances", "Precision", "Recall", "mAP@50"]
            ],
            width="stretch",
            hide_index=True,
        )

        weakest_classes = sorted(
            per_class.items(),
            key=lambda item: item[1]["mAP_50"],
        )[:3]
        weakest_summary = "; ".join(
            (
                f"{name.replace('_', ' ')} "
                f"(P {vals['precision'] * 100:.1f}%, "
                f"R {vals['recall'] * 100:.1f}%, "
                f"mAP@50 {vals['mAP_50'] * 100:.1f}%)"
            )
            for name, vals in weakest_classes
        )
        low_support = [
            f"{name.replace('_', ' ')} ({count})"
            for name, count in class_support.items()
            if count < 10
        ]
        support_summary = (
            ", ".join(low_support)
            if test_labels_dir.is_dir() and low_support
            else (
                "Test-label counts are unavailable."
                if not test_labels_dir.is_dir()
                else "No classes have fewer than 10 test instances."
            )
        )
        st.markdown(
            f"""
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid #00a896; border-radius:12px; padding:1.2rem; margin-top:1rem;">
                <h4 style="margin:0 0 0.6rem 0; color:#0f4c81;">🔎 Key Findings and Limitations</h4>
                <ul style="margin:0; padding-left:1.2rem; color:#334155; line-height:1.7;">
                    <li><b>Weakest classes:</b> {weakest_summary}.</li>
                    <li><b>Background false detections:</b> The raw confusion matrix shows litter predicted on background, particularly for <code>other_litter</code>.</li>
                    <li><b>Few test examples:</b> {support_summary}; limited examples make these classes harder to evaluate reliably.</li>
                    <li><b>Future improvements:</b> Add training examples for weak classes and tune the confidence threshold to balance precision and recall.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Visual Artifacts Gallery
    st.markdown("### 🖼️ Diagnostic Plots & Curves")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Confusion Matrix",
            "Precision-Recall Curves",
            "Batch Ground Truth vs Predictions",
            "Training History (25 Epochs)",
        ]
    )

    def show_evaluation_plot(filename, caption, plot_dir=EVAL_DIR):
        plot_path = plot_dir / filename
        if plot_path.is_file():
            st.image(
                str(plot_path),
                caption=f"{caption} Click the image to enlarge.",
                width="stretch",
            )
        else:
            st.info(f"Plot not found: `{plot_path.name}`.")

    with tab1:
        show_evaluation_plot(
            "confusion_matrix_normalized.png",
            "Normalized (percentages): rows are predictions and columns are true classes; the diagonal shows correct matches.",
        )
        show_evaluation_plot(
            "confusion_matrix.png",
            "Raw counts: rows are predictions and columns are true classes; off-diagonal and background cells show errors.",
        )

    with tab2:
        show_evaluation_plot(
            "BoxPR_curve.png",
            f"Precision–Recall: curves closer to the top-right indicate better performance; overall mAP@50 is {map50 * 100:.2f}%.",
        )
        show_evaluation_plot(
            "BoxF1_curve.png",
            "F1–Confidence: the peak marks a confidence threshold that best balances precision and recall.",
        )
        show_evaluation_plot(
            "BoxP_curve.png",
            "Precision–Confidence: shows how often predictions are correct as the confidence threshold changes.",
        )
        show_evaluation_plot(
            "BoxR_curve.png",
            "Recall–Confidence: shows how the share of detected true objects changes as the confidence threshold changes.",
        )

    with tab3:
        st.markdown(
            """
            Compare the same test batch to spot missed objects, incorrect classes, and box-localization errors.
            """
        )
        show_evaluation_plot(
            "val_batch0_labels.jpg",
            "Ground truth: human-annotated object boxes and class labels for test batch 0.",
        )
        show_evaluation_plot(
            "val_batch0_pred.jpg",
            "Predictions: compare the model's boxes and labels with the ground truth above.",
        )

    with tab4:
        show_evaluation_plot(
            "results.png",
            "Training history: decreasing losses and improving validation metrics suggest learning; widening gaps can indicate overfitting.",
            TRAIN_DIR,
        )

# -----------------------------------------------------------------------------
# PAGE 5: About the Project
# -----------------------------------------------------------------------------
def _render_about_content():
    st.markdown(
        """
        <div style="margin-bottom:1.5rem;">
            <h1 style="color:#0f4c81; font-weight:800; margin:0;">🎓 About the Project & University Defense</h1>
            <p style="color:#64748b; margin-top:0.3rem;">Project background, environmental context, mathematical formulation, and defense preparation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.2, 0.8])

    with col1:
        st.markdown("### 1. Problem Statement & Motivation")
        st.markdown(
            """
            * **Ecological Impact:** Over 14 million tons of plastic enter the oceans annually. Shoreline litter degrades into toxic microplastics that enter marine food webs and drinking supplies.
            * **Limitations of Manual Cleanups:** Traditional surveys require manual labor, which is physically hazardous, logistically expensive, and lacks spatial granularity.
            * **Computer Vision Solution:** Automated detection using single-stage deep neural networks allows automated monitoring via coastal cameras, cleanup rovers, or drones.
            """
        )

        st.markdown("### 2. Deep Learning Architecture")
        st.markdown(
            """
            * **Model:** Ultralytics YOLOv8 Nano (`yolov8n`)
            * **Type:** Single-Stage Convolutional Object Detector
            * **Parameters:** 3.1 Million weights (8.6 GFLOPs)
            * **Transfer Learning:** Initialized with weights pretrained on COCO (80 classes), then fine-tuned on our specialized coastal litter dataset.
            * **Loss Function Formulation:**
            """
        )
        st.latex(
            r"\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}"
        )
        st.markdown(
            """
            * **CIoU Loss:** Accounts for overlap area, center point distance, and aspect ratio discrepancies.
            * **BCE Loss:** Binary Cross-Entropy evaluating classification probability for each of the 7 classes.
            * **DFL Loss:** Distribution Focal Loss optimizing fine-grained sub-pixel bounding box boundaries.
            """
        )

    with col2:
        st.markdown("### 3. Local Hardware Architecture")
        hw = get_hardware_info()
        st.markdown(
            f"""
            <div style="background:white; border:1px solid #e2e8f0; border-radius:12px; padding:1.2rem; font-size:0.9rem;">
                <p><b>Operating System:</b> Windows 11 Home (64-bit)</p>
                <p><b>Processor:</b> Intel Core i5-14450HX (10 cores, 16 threads)</p>
                <p><b>GPU:</b> NVIDIA GeForce RTX 3050 6GB Laptop GPU</p>
                <p><b>CUDA Acceleration:</b> CUDA 12.4 enabled (PyTorch 2.6.0)</p>
                <p><b>VRAM:</b> 6.0 GB Dedicated High-Bandwidth GDDR6</p>
                <p><b>Inference Latency:</b> ~6.5 ms / frame (~150 FPS)</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 4. Verified Target Classes")
        st.markdown(
            """
            The model detects exclusively the **7 verified classes** defined in `dataset.yaml`:
            """
        )
        for idx, name in enumerate(CLASS_NAMES):
            st.markdown(
                f"- `Class {idx}`: **{name}** ({CLASS_ICONS.get(name, '•')})"
            )

    st.markdown("---")

    st.markdown("### 5. Academic Limitations & Future Work")
    col_lim1, col_lim2 = st.columns(2)
    with col_lim1:
        st.markdown(
            """
            #### ⚠️ Current Limitations:
            * **Small & Buried Objects:** Debris partially submerged under wet sand or sea foam exhibits reduced IoU overlap.
            * **Extreme Sun Glare:** Harsh coastal sunlight reflections on wet plastic can confuse classification.
            * **Rare Classes:** Categories with fewer training samples (e.g., plastic containers) achieve lower mAP than prevalent items like bottles.
            """
        )
    with col_lim2:
        st.markdown(
            """
            #### 🚀 Next Research Steps:
            * **Multi-Spectral Drone Imaging:** Integrate infrared/thermal cameras to distinguish plastics from natural organic seaweed.
            * **Edge Deployment:** Package model into ONNX/TensorRT format for embedded deployment on NVIDIA Jetson or Raspberry Pi rovers.
            * **Temporal Tracking (ByteTRACK):** Prevent double-counting of debris across continuous video frames during beach surveys.
            """
        )


def render_demo_videos():
    st.markdown("### 🎬 Beach Litter Detection Demos")
    st.markdown(
        "Compare each short beach clip with the same footage annotated by the trained YOLO model."
    )

    demo_descriptions = {
        "shoreline-litter": (
            "Littered shoreline",
            "A wide beach view with scattered shoreline debris and litter.",
        ),
        "floating-bottle": (
            "Bottle in coastal water",
            "A close view of a discarded bottle in shallow coastal water.",
        ),
        "polluted-beach": (
            "Heavily littered beach",
            "A beach scene with visible debris across the sand.",
        ),
    }

    processed_videos = sorted(DEMO_PROCESSED_DIR.glob("*_detected.mp4"))
    if not processed_videos:
        st.info(
            "No processed demo clips are available yet. Add 10–20 second beach footage "
            "(MP4, AVI, or MOV) to `demo_videos/` and process it to create a demo."
        )
        return

    for processed_path in processed_videos:
        demo_name = processed_path.stem.removesuffix("_detected")
        title, description = demo_descriptions.get(
            demo_name,
            (demo_name.replace("-", " ").title(), "Beach footage processed by the litter detector."),
        )
        st.markdown(f"#### {title}")
        st.caption(description)
        original_path = DEMO_ORIGINAL_DIR / f"{demo_name}.mp4"
        original_col, detected_col = st.columns(2)
        with original_col:
            st.markdown("**Original video**")
            if original_path.is_file():
                st.video(original_path.read_bytes(), format="video/mp4")
            else:
                st.info("The original demo clip is not available in `demo_videos/original/`.")
        with detected_col:
            st.markdown("**YOLO detections**")
            st.video(processed_path.read_bytes(), format="video/mp4")


def render_about():
    about_tab, demos_tab = st.tabs(["About the Project", "Demo Videos"])
    with about_tab:
        _render_about_content()
    with demos_tab:
        render_demo_videos()


# -----------------------------------------------------------------------------
# Main Application Controller
# -----------------------------------------------------------------------------
def main():
    render_sidebar()

    current_page = st.session_state.get("nav_page", "Dashboard")

    if current_page == "Dashboard":
        render_dashboard()
    elif current_page == "Detect Litter":
        render_detect_litter()
    elif current_page == "Detection History":
        render_history()
    elif current_page == "Model Evaluation":
        render_evaluation()
    elif current_page == "About the Project":
        render_about()


if __name__ == "__main__":
    main()
