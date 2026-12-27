
"""Run YOLO object detection on images, videos, or a webcam."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse and validate inference arguments."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--weights", required=True, help="Path to YOLO model weights")
    parser.add_argument(
        "--source",
        required=True,
        help="Image/video path or webcam index, such as 0",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum detection confidence (0.0 to 1.0)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save-dir", default="outputs")

    args = parser.parse_args()

    if not Path(args.weights).is_file():
        parser.error(f"Model weights not found: {args.weights}")

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0.0 and 1.0.")

    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32.")

    if args.source.isdigit():
        args.source = int(args.source)
    elif not Path(args.source).is_file():
        parser.error(f"Input source not found: {args.source}")

    return args


def main():
    """Load the model, run inference, and print detections."""
    args = parse_args()

    model = YOLO(args.weights)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.save_dir,
        name="predictions",
    )

    print(f"\nProcessed {len(results)} result item(s).")

    total_detections = 0

    for result in results:
        print(f"\nImage: {result.path}")

        if result.boxes is None or len(result.boxes) == 0:
            print("No objects detected.")
            continue

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            coordinates = [round(value, 2) for value in box.xyxy[0].tolist()]

            total_detections += 1

            print(
                f"Class: {result.names[class_id]} | "
                f"Confidence: {confidence:.4f} | "
                f"Bounding box (xyxy): {coordinates}"
            )

    print(f"\nTotal detections: {total_detections}")
    print(f"Annotated results saved under: {args.save_dir}")


if __name__ == "__main__":
    main()
