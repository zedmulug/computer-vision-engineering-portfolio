
"""Evaluate trained YOLO weights on a validation or test dataset split."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse and validate evaluation arguments."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--weights", required=True, help="Path to trained YOLO weights")
    parser.add_argument("--data", type=Path, default=Path("data.yaml"))
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Dataset split to evaluate",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if not Path(args.weights).is_file():
        parser.error(f"Model weights not found: {args.weights}")

    if not args.data.is_file():
        parser.error(f"Dataset configuration not found: {args.data}")

    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32.")

    return args


def main():
    """Evaluate the model and display detection metrics."""
    args = parse_args()

    print(f"Model weights: {args.weights}")
    print(f"Dataset configuration: {args.data}")
    print(f"Evaluation split: {args.split}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")

    model = YOLO(args.weights)

    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
    )

    print("\nDetection evaluation results")
    print("-" * 35)
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")

    print("\nPer-class AP50-95")
    print("-" * 35)

    for class_id, ap in enumerate(metrics.box.maps):
        class_name = model.names[class_id]
        print(f"{class_name}: {ap:.4f}")


if __name__ == "__main__":
    main()
