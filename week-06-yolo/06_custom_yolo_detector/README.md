# Project 06 — YOLO11 Object Detection Pipeline

## Overview

An object-detection project built with Ultralytics YOLO11, PyTorch, OpenCV, and FastAPI.

The project explores the object-detection workflow, from bounding-box concepts and pretrained-model inference to dataset preparation, custom model training, evaluation, and API development. Training and custom-model evaluation remain outstanding.

The current implementation includes a pretrained YOLO11n inference experiment, configurable training and evaluation scripts, a FastAPI inference service, and automated tests.

**Project status:** Inference pipeline and supporting code implemented. Custom dataset preparation and fine-tuning remain in progress.

## Learning Objectives

- Understand bounding-box representations and coordinate conversion.
- Convert normalized YOLO coordinates into pixel coordinates.
- Understand Intersection over Union (IoU).
- Run object detection using pretrained YOLO weights.
- Interpret predicted classes, confidence scores, and bounding boxes.
- Understand precision, recall, mAP50, and mAP50-95.
- Prepare datasets in YOLO annotation format.
- Build a REST API for object-detection inference.

## Technologies

- Python
- PyTorch
- Ultralytics YOLO11
- OpenCV
- FastAPI
- Pillow
- Pytest

## Project Structure

```text
06_custom_yolo_detector/
├── app.py
├── data.yaml
├── detect.py
├── evaluate.py
├── train.py
├── README.md
├── .gitignore
├── dataset/
│   └── README.md
└── tests/
    └── test_scripts.py
```

Model weights, datasets, test images, and generated predictions are excluded from Git.

## Installation

From the project directory, install the repository dependencies:

```bash
pip install -r requirements.txt
```

Install the additional HTTP client dependency for API testing:

```bash
pip install httpx
```

## Dataset Preparation

The project uses the YOLO object-detection dataset format.

Expected structure:

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each image should have a corresponding annotation file.

YOLO annotation format:

```text
class_id x_center y_center width height
```

Coordinates are normalized to the range 0–1 relative to image dimensions.

The dataset configuration is stored in `data.yaml`:

```yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

names:
  0: cat
  1: dog
```

The dataset must contain valid bounding-box annotations and separate training, validation, and test splits.

See `dataset/README.md` for additional preparation instructions.

## Pretrained Model Inference

The project uses the YOLO11n pretrained model.

Run inference on an image:

```bash
python detect.py --weights yolo11n.pt --source path/to/image.jpg
```

Adjust the confidence threshold:

```bash
python detect.py --weights yolo11n.pt --source path/to/image.jpg --conf 0.50
```

The inference script reports:

- Predicted object class
- Detection confidence
- Bounding-box coordinates in `xyxy` format
- Total number of detections

Annotated predictions are saved under the configured output directory.

Note: YOLO's `xyxy` prediction coordinates are expressed in the original source-image coordinate system.

## Training a Custom Model

After preparing the annotated dataset, run:

```bash
python train.py --data data.yaml --model yolo11n.pt --epochs 50 --device cpu
```

For a CUDA-enabled environment, use:

```bash
python train.py --data data.yaml --model yolo11n.pt --epochs 50 --device 0
```

The training script supports configurable epochs, image size, batch size, device, and output directory.

The best checkpoint is expected at:

```text
runs/detect/custom_cat_dog/weights/best.pt
```

Custom training has not yet been completed because the annotated cat-and-dog dataset is still to be prepared.

## Model Evaluation

Evaluate the validation split:

```bash
python evaluate.py --weights runs/detect/custom_cat_dog/weights/best.pt --data data.yaml --split val
```

Evaluate the test split:

```bash
python evaluate.py --weights runs/detect/custom_cat_dog/weights/best.pt --data data.yaml --split test
```

The evaluation script reports:

| Metric    | Description                                                     |
| --------- | --------------------------------------------------------------- |
| Precision | Correct positive detections among all predicted positives       |
| Recall    | Correctly detected objects among all ground-truth objects       |
| mAP50     | Mean average precision at IoU 0.50                              |
| mAP50-95  | Mean average precision averaged across IoU thresholds 0.50–0.95 |

Custom-model evaluation results will be added after training.

## FastAPI Inference Service

The API import and error-handling behavior have been tested. Successful inference using trained custom weights remains to be verified.

Set the trained model path in PowerShell:

```powershell
$env:YOLO_WEIGHTS = "runs/detect/custom_cat_dog/weights/best.pt"
```

Start the service:

```bash
uvicorn app:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Endpoint  | Method | Purpose                                   |
| --------- | ------ | ----------------------------------------- |
| `/`       | GET    | API information                           |
| `/health` | GET    | Model availability                        |
| `/detect` | POST   | Run object detection on an uploaded image |

The API supports JPEG, PNG, and WEBP uploads, with a 10 MB file-size limit.

If model weights are unavailable, the service can still start, but the detection endpoint returns HTTP 503.

## Experimental Observations

An initial experiment used pretrained YOLO11n weights on a local image containing balls.

The pretrained model classified several objects as oranges, demonstrating that model predictions can be incorrect when the object differs from the model's learned categories.

Confidence-threshold experiment:

| Confidence threshold | Detections |
| -------------------- | ---------: |
| 0.25                 |         12 |
| 0.50                 |          8 |
| 0.75                 |          1 |

Increasing the confidence threshold reduced the number of returned detections.

These observations demonstrate confidence-threshold behavior. They are not accuracy measurements or formal model evaluation results.

## Automated Testing

Run the test suite:

```bash
python -m pytest tests -v
```

**Current result: 10 tests passed.**

The tests cover:

- API home endpoint.
- API health endpoint.
- Missing model handling.
- Unsupported upload formats.
- Invalid image uploads.
- Oversized image uploads.
- Invalid training arguments.
- Invalid detection confidence.
- Invalid evaluation split.

## Limitations

- Custom cat-and-dog training has not yet been performed.
- No custom-model precision, recall, or mAP results are available yet.
- Pretrained COCO predictions do not establish performance on a custom cat-and-dog dataset.
- CPU-based training can be slow.
- The API is a development implementation, not a production-hardened service.

Before public deployment, add authentication, request-rate limiting, stronger upload controls, concurrency management, and appropriate resource limits.

## Future Improvements

1. Prepare and document a properly licensed cat-and-dog detection dataset.
2. Validate YOLO annotations and dataset splits.
3. Fine-tune YOLO11n using GPU acceleration.
4. Evaluate precision, recall, mAP50, and mAP50-95.
5. Inspect false positives and false negatives.
6. Add inference examples and evaluation visualizations.
7. Improve and deploy the FastAPI service.

## Reproducibility

Training configuration, dataset configuration, model weights, and evaluation metrics should be recorded for each completed experiment.

Large datasets and model checkpoints are intentionally excluded from GitHub. Users should obtain the dataset from its original licensed source and reproduce the training workflow locally or in a GPU-enabled environment.
