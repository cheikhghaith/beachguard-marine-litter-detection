"""
Beach Litter Detection - Inference & Testing Script
Runs detection on beach images, draws bounding boxes, displays confidence scores,
and saves the annotated output images.
"""

import sys
import argparse
import subprocess
import tempfile
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass



def parse_args():
    parser = argparse.ArgumentParser(description="Detect litter in beach images using trained YOLO model")
    parser.add_argument("--source", type=str, default="test_samples", help="Path to an image file or folder of images")
    parser.add_argument("--video", type=str, help="Path to an MP4, AVI, or MOV video")
    parser.add_argument("--weights", type=str, default="models/best.pt", help="Path to model weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.0 to 1.0)")
    parser.add_argument("--save-dir", type=str, default="results/predictions", help="Directory to save annotated images")
    parser.add_argument("--video-output-dir", type=str, default="results/videos", help="Directory to save annotated videos")
    return parser.parse_args()


def process_video(
    video_path: str,
    output_dir: str = "results/videos",
    weights_path: str = "models/best.pt",
    confidence: float = 0.25,
    model=None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
):
    """Detect litter in every video frame and save a browser-compatible H.264 MP4."""
    import cv2

    input_path = Path(video_path)
    if input_path.suffix.lower() not in {".mp4", ".avi", ".mov"}:
        raise ValueError("Video must have an .mp4, .avi, or .mov extension.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Video file not found: {input_path}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence threshold must be between 0.0 and 1.0.")

    if model is None:
        weights_file = Path(weights_path)
        if not weights_file.is_file():
            fallback = Path("models/yolov8n.pt")
            if fallback.is_file():
                print(f"[NOTE] '{weights_file}' not found. Using pretrained base model: {fallback}")
                weights_file = fallback
            else:
                raise FileNotFoundError(f"Model weights not found: {weights_file}")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install ultralytics") from exc

        model = YOLO(str(weights_file))

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "H.264 video encoding requires imageio-ffmpeg. Install it with: "
            "pip install imageio-ffmpeg"
        ) from exc

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video file: {input_path}")

    frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Video contains no readable frames: {input_path}")

    height, width = frame.shape[:2]
    output_width = width + width % 2
    output_height = height + height % 2
    output_name = (
        f"{input_path.stem}_detected_{datetime.now():%Y%m%d_%H%M%S}_"
        f"{uuid.uuid4().hex[:6]}.mp4"
    )
    final_path = output_path / output_name
    class_counts = Counter()
    frames_processed = 0
    progress_interval = max(1, frame_total // 100) if frame_total > 0 else 1

    try:
        with tempfile.TemporaryDirectory(prefix="beachguard_video_", dir=output_path) as temp_dir:
            temp_path = Path(temp_dir)
            intermediate_path = temp_path / "annotated.mp4"
            encoded_path = temp_path / "encoded.mp4"
            writer = cv2.VideoWriter(
                str(intermediate_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (output_width, output_height),
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError("Could not initialize the temporary video writer.")

            try:
                while ok:
                    result = model.predict(source=frame, conf=confidence, verbose=False)[0]
                    boxes = result.boxes
                    for class_id in boxes.cls.tolist():
                        class_name = result.names.get(int(class_id), f"Class {int(class_id)}")
                        class_counts[class_name] += 1

                    annotated_frame = result.plot()
                    if output_width != width or output_height != height:
                        annotated_frame = cv2.copyMakeBorder(
                            annotated_frame,
                            0,
                            output_height - height,
                            0,
                            output_width - width,
                            cv2.BORDER_CONSTANT,
                            value=(0, 0, 0),
                        )
                    writer.write(annotated_frame)
                    frames_processed += 1

                    should_report = (
                        frames_processed % progress_interval == 0
                        or (frame_total > 0 and frames_processed >= frame_total)
                    )
                    if progress_callback is not None:
                        progress_callback(frames_processed, frame_total)
                    elif should_report:
                        total_text = str(frame_total) if frame_total > 0 else "?"
                        print(
                            f"\rProcessing frames: {frames_processed}/{total_text}",
                            end="",
                            flush=True,
                        )

                    ok, frame = capture.read()
            finally:
                writer.release()

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-loglevel",
                        "error",
                        "-i",
                        str(intermediate_path),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "23",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        str(encoded_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                details = exc.stderr.strip() or str(exc)
                raise RuntimeError(f"Could not encode the output as H.264 MP4: {details}") from exc

            if not encoded_path.is_file() or encoded_path.stat().st_size == 0:
                raise RuntimeError("H.264 encoding completed without producing an output video.")
            encoded_path.replace(final_path)
    finally:
        capture.release()

    total_detections = sum(class_counts.values())
    print()
    print("=" * 60)
    print(f"VIDEO DETECTION SUMMARY: {frames_processed} frame(s) processed")
    print(f"Total detections: {total_detections}")
    if class_counts:
        for class_name, count in sorted(class_counts.items()):
            print(f"  {class_name}: {count}")
    else:
        print("  No litter detected.")
    print(f"Annotated H.264 video saved to: {final_path.resolve()}")
    print("=" * 60)

    return final_path, {
        "frames_processed": frames_processed,
        "total_detections": total_detections,
        "detections_per_class": dict(class_counts),
    }


def predict():
    args = parse_args()

    if args.video:
        process_video(
            args.video,
            output_dir=args.video_output_dir,
            weights_path=args.weights,
            confidence=args.conf,
        )
        return

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        # Fallback to yolov8n.pt if best.pt hasn't been trained yet
        fallback = Path("models/yolov8n.pt")
        if fallback.is_file():
            print(f"[NOTE] '{args.weights}' not found. Using pretrained base model: {fallback}")
            weights_path = fallback
        else:
            print(f"[ERROR] Model weights '{args.weights}' not found!")
            print("Please train a model first using 'python train.py' or pass valid weights via --weights.")
            sys.exit(1)

    source_path = Path(args.source)
    if not source_path.exists():
        print(f"[ERROR] Source path '{args.source}' does not exist!")
        print("Please place a test image in 'test_samples/' or specify a valid file path.")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Ultralytics is not installed. Please run: pip install ultralytics")
        sys.exit(1)

    print("=" * 65)
    print("🔍 BEACH LITTER DETECTION INFERENCE")
    print(f"  • Model Weights       : {weights_path.resolve()}")
    print(f"  • Input Source        : {source_path.resolve()}")
    print(f"  • Confidence Threshold: {args.conf}")
    print(f"  • Output Directory    : {Path(args.save_dir).resolve()}")
    print("=" * 65)

    model = YOLO(str(weights_path))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Run inference
    results = model.predict(
        source=str(source_path),
        conf=args.conf,
        save=True,
        project=str(save_dir.parent),
        name=save_dir.name,
        exist_ok=True,
        verbose=False
    )

    total_images = len(results)
    total_detections = 0

    print(f"\nProcessing {total_images} image(s)...\n")

    for idx, r in enumerate(results, 1):
        img_name = Path(r.path).name
        boxes = r.boxes
        num_detected = len(boxes)
        total_detections += num_detected

        print(f"[{idx}/{total_images}] Image: {img_name}")
        print("-" * 50)

        if num_detected == 0:
            print("  ℹ️  NO LITTER DETECTED")
            print("      Explanation: No waste objects were detected above the")
            print(f"      confidence threshold of {args.conf * 100:.0f}%.")
            print("      This could mean:")
            print("        1. The beach area in this photograph is clean.")
            print("        2. Any litter present is too distant, blurred, or occluded.")
            print("        3. Try lowering the threshold: python predict.py --conf 0.15")
        else:
            print(f"  🎯 Found {num_detected} litter item(s):")
            print(f"  {'Class':<20} | {'Confidence':<12} | {'Bounding Box [x1, y1, x2, y2]'}")
            print("  " + "-" * 55)

            for b in boxes:
                cls_id = int(b.cls[0].item())
                cls_name = r.names.get(cls_id, f"Class {cls_id}")
                conf = float(b.conf[0].item())
                xyxy = [round(float(coord), 1) for coord in b.xyxy[0].tolist()]

                print(f"  {cls_name:<20} | {conf * 100:>6.1f}%     | {xyxy}")

        print()

    print("=" * 65)
    print(f"✨ INFERENCE SUMMARY: Detected {total_detections} object(s) across {total_images} image(s).")
    print(f"📁 Annotated images saved in: {save_dir.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    predict()
