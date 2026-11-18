# BeachGuard: Beach Litter Detection

BeachGuard detects and classifies marine litter in beach images and videos using a fine-tuned Ultralytics YOLO model. It includes a command-line interface, an interactive menu, and a Streamlit dashboard.

## Features

- Detects seven litter classes: bottle, can, plastic bag, plastic container, styrofoam, carton, and other litter.
- Processes a single image or a folder of images and saves annotated predictions.
- Processes MP4, AVI, and MOV video frame by frame, reports progress and per-class counts, and saves browser-compatible H.264 MP4 output.
- Provides image and video detection, evaluation plots, and side-by-side demo clips in the Streamlit app.
- Includes a CLI and an interactive `main.py` menu.

## Install

Use Python 3.10 or later. In PowerShell, clone the repository and create an environment:

```powershell
git clone https://github.com/cheikhghaith/beachguard-marine-litter-detection.git
cd beachguard-marine-litter-detection
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-web.txt
```

For NVIDIA GPU acceleration, install the PyTorch build suitable for your CUDA version following the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

Dataset files, custom trained weights, virtual environments, and generated outputs are intentionally excluded from Git. The repository includes the small pretrained `yolov8n.pt` starting weights; training and evaluation require the dataset layout configured in `dataset.yaml`. For custom litter detection, train the model or provide a trained `models/best.pt` checkpoint.

## Run

### Image detection (CLI)

```powershell
python predict.py --source test_samples --weights models\best.pt --conf 0.25
```

Set `--source` to an image path or a folder. Annotated images are saved under `results/predictions/` by default.

### Video detection (CLI)

```powershell
python predict.py --video "C:\path\to\beach-video.mp4" --weights models\best.pt --conf 0.25
```

MP4, AVI, and MOV inputs are supported. The H.264 annotated video and frame-by-frame detection summary are saved under `results/videos/` by default.

### Interactive menu

```powershell
python main.py
```

Choose image or video detection from the menu and follow the prompts.

### Streamlit app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The app includes image and video upload, evaluation metrics and plots, and original-versus-detected demo clips.

### Training and evaluation

```powershell
python train.py --epochs 30 --batch 8 --imgsz 640
python evaluate.py --weights models\best.pt --split test
```

These commands require the dataset locally; dataset contents are not included in this repository.

## Evaluation results

The saved test evaluation covers 150 images and 521 labeled objects:

| Metric | Result |
|---|---:|
| Precision | 26.42% |
| Recall | 29.77% |
| mAP@50 | 24.15% |
| mAP@50–95 | 18.16% |

## Limitations and future work

Performance is uneven across classes. On the saved test evaluation, plastic containers had 0% precision and recall and 8.13% mAP@50 (6 test objects); styrofoam had 8.79% mAP@50 (7 objects), and carton had 13.37% mAP@50. These small test counts make per-class estimates less reliable. Bottle performed best at 48.73% mAP@50, while other litter had 20.06% recall across 314 test objects.

The raw confusion matrix also shows many background regions classified as `other_litter`, indicating false detections on background. Future work should add representative training data for weak and underrepresented classes, then tune the confidence threshold against validation data to balance precision and recall.

## Repository hygiene

The `.gitignore` excludes virtual environments, datasets, model weights, generated results, and ordinary MP4 files. Small, compressed demo videos under `demo_videos/original/` and `demo_videos/processed/` are explicitly included; full-size raw footage and prediction outputs should remain untracked.
