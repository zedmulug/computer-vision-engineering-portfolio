
"""Train a YOLO object detector using a dataset described by data.yaml.

Example:
    python train.py --data data.yaml --model yolo11n.pt --epochs 50 --device cpu
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    """Parse and validate training arguments."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--data", type=Path, default=Path("data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="custom_cat_dog")

    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32.")

    if args.batch < 1:
        parser.error("--batch must be at least 1.")

    if args.workers < 0:
        parser.error("--workers cannot be negative.")

    return args


def main():
    """Load the YOLO model and start training."""
    args = parse_args()

    print(f"Dataset configuration: {args.data}")
    print(f"Pretrained model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Device: {args.device}")

    model = YOLO(args.model)

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
    )

    print("Training completed successfully.")
    print(
        f"Best model weights: "
        f"{args.project}/{args.name}/weights/best.pt"
    )


if __name__ == "__main__":
    main()
