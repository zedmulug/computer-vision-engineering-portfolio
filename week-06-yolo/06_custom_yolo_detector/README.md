# Custom YOLO11 Cat and Dog Object Detection

## Custom Model Training

A custom YOLO11n object detector was trained to detect two classes: Cats and Dogs.

### Dataset

- Source: [Roboflow Cats-Dogs Dataset](https://app.roboflow.com/zerihun-mulugeta/cats-dogs-y84y9-k6i0d/dataset)
- License: CC BY 4.0
- Training images: 128
- Validation images: 16
- Test images: 16
- Classes: Cats and Dogs
- Total annotated objects: 271

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO11n |
| Epochs | 30 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Optimizer | Ultralytics default |
| Device | NVIDIA Tesla T4 |
| Random seed | 42 |
| Early stopping patience | 10 |

### Test-Set Evaluation

The trained model was evaluated on the independent test split.

| Metric | Result |
|---|---:|
| Precision | 38.45% |
| Recall | 77.92% |
| mAP50 | 45.70% |
| mAP50-95 | 29.76% |

### Per-Class Results

| Class | Images | Objects | AP50-95 |
|---|---:|---:|---:|
| Cats | 7 | 11 | 26.91% |
| Dogs | 9 | 12 | 32.62% |

### Detection Examples

The following images show predictions from the custom-trained YOLO11n model on test images.

**Cat Detection**

![Custom YOLO11 cat detection](screenshots/cat_detection.jpg)

**Dog Detection**

![Custom YOLO11 dog detection](screenshots/dog_detection.jpg)

### Limitations and Future Improvements

- The dataset is small, with only 128 training images.
- Test performance is substantially lower than validation performance.
- The model produces some false positives and incorrect class predictions.
- Expand the training dataset and improve its diversity.
- Investigate data augmentation and hyperparameter tuning.
- Evaluate performance on a larger, more diverse test dataset.

The trained checkpoint (`best.pt`) is stored locally and excluded from Git using `.gitignore`. Dataset files and training artifacts are also excluded from version control.

## FastAPI Deployment and Inference Testing

The trained YOLO11n model is served through a FastAPI application.

### Configure the Model Checkpoint

From the project directory, set the model checkpoint path in Windows Command Prompt:

```cmd
set YOLO_WEIGHTS=weights\best.pt
```

### Start the API

```bash
python -m uvicorn app:app --reload
```

The API runs locally at:

`http://127.0.0.1:8000`

Interactive API documentation is available at:

`http://127.0.0.1:8000/docs`

### API Features

- Model loading from a configurable checkpoint path.
- Health-check endpoint.
- Image detection endpoint.
- Confidence threshold filtering.
- Input validation and error handling.
- JSON-based detection responses.

### Inference Verification

The API was tested using the custom-trained model checkpoint.

| Test Image | Confidence Threshold | Result |
|---|---:|---|
| Cat image | 0.50 | HTTP 200, one Cats detection |
| Dog image | 0.50 | HTTP 200, one Dogs detection |

The returned detections included class labels and confidence scores.

A comparison at a confidence threshold of 0.25 produced two detections for each example image, while a threshold of 0.50 produced one detection for each.

A higher confidence threshold filters lower-confidence predictions; it does not necessarily improve model accuracy.

## Automated Testing

The project includes automated tests using pytest.

Run the tests from the project directory:

```bash
python -m pytest tests -v
```

**Latest test result:**

```text
10 passed
```

The tests cover project functionality and API-related validation.

## Project Structure

```text
06_custom_yolo_detector/
├── app.py
├── data.yaml
├── train.py
├── evaluate.py
├── detect.py
├── README.md
├── dataset/
│   └── README.md
├── tests/
│   └── test_scripts.py
├── screenshots/
│   ├── cat_detection.jpg
│   └── dog_detection.jpg
└── .gitignore
```

Dataset files, trained model checkpoints, and generated experiment outputs are excluded from Git where appropriate.

## Reproducibility

To reproduce the project:

1. Clone the repository.
2. Install the required Python dependencies.
3. Download and prepare the dataset using the documented source.
4. Configure `data.yaml` with the dataset paths and class names.
5. Train the model using `train.py`.
6. Evaluate the trained checkpoint using `evaluate.py`.
7. Run inference using `detect.py`.
8. Configure the checkpoint path and launch the FastAPI application.

Refer to the dataset documentation and repository-level `requirements.txt` for setup instructions.

## Engineering Skills Demonstrated

- Custom object detection using YOLO11.
- Dataset preparation and annotation management.
- Transfer learning and GPU-based model training.
- Model evaluation using precision, recall, and mAP.
- Image inference and bounding-box visualization.
- REST API development using FastAPI.
- Automated testing using pytest.
- Python project organization and version control.
- Technical documentation and reproducibility.

**Project status:** Custom training, independent test evaluation, inference, FastAPI deployment, and automated testing completed.