# Dataset Documentation

## Dataset Source

- **Name:** Cats-Dogs Object Detection Dataset
- **Source:** [Roboflow Universe – Cats-Dogs](https://app.roboflow.com/zerihun-mulugeta/cats-dogs-y84y9-k6i0d/dataset)
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International)
- **Classes:** Cats, Dogs

## Dataset Structure

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Dataset Statistics

| Split | Images | Label files |
|---|---:|---:|
| Training | 128 | 128 |
| Validation | 16 | 16 |
| Testing | 16 | 16 |
| **Total** | **160** | **160** |

There are 271 annotated objects across the dataset:
- Cats: 137
- Dogs: 134

## Annotation Format

Labels use the YOLO object-detection format:

```text
class_id x_center y_center width height
```

Bounding-box coordinates are normalized to the range 0–1 relative to image dimensions.

Class mapping:

```yaml
names:
  0: Cats
  1: Dogs
```

## Dataset Policy

The dataset is stored locally and excluded from Git using `.gitignore` to avoid uploading the complete dataset to the portfolio repository.

Users reproducing this project should obtain the dataset from its original source and comply with its CC BY 4.0 attribution requirements.
