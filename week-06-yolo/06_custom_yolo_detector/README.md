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

| Parameter               | Value               |
| ----------------------- | ------------------- |
| Architecture            | YOLO11n             |
| Epochs                  | 30                  |
| Image size              | 640 × 640           |
| Batch size              | 8                   |
| Optimizer               | Ultralytics default |
| Device                  | NVIDIA Tesla T4     |
| Random seed             | 42                  |
| Early stopping patience | 10                  |

### Test-Set Evaluation

The trained model was evaluated on the independent test split.

| Metric    | Result |
| --------- | -----: |
| Precision | 38.45% |
| Recall    | 77.92% |
| mAP50     | 45.70% |
| mAP50-95  | 29.76% |

### Per-Class Results

| Class | Images | Objects | AP50-95 |
| ----- | -----: | ------: | ------: |
| Cats  |      7 |      11 |  26.91% |
| Dogs  |      9 |      12 |  32.62% |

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

### Start the API

Set the model checkpoint path:

```cmd
set YOLO_WEIGHTS=weights\best.pt
```
