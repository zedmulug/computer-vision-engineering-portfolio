# Dataset layout

Place your own annotated dataset here:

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

For every image, create a matching `.txt` label file. Each object is one row:

```text
class_id x_center y_center width height
```

Coordinates are normalized to the range 0–1. Class IDs in this example are `0` for cat and `1` for dog. Keep the test split separate and do not use it to tune the model. Do not commit a large dataset unless licensing and repository size permit it.
