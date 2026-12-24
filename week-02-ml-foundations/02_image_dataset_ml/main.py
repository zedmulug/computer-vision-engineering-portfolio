
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def extract_features(image_path: Path) -> dict:
    """
    Extract handcrafted numerical features from an image.

    Features:
    - Mean RGB values
    - Standard deviation of RGB values
    - Aspect ratio
    """
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.load()

        pixels = np.asarray(image, dtype=np.float32)

        means = pixels.mean(axis=(0, 1))
        stds = pixels.std(axis=(0, 1))

        width, height = image.size

        if height == 0:
            raise ValueError(f"Invalid image dimensions: {image_path}")

        return {
            "mean_red": float(means[0]),
            "mean_green": float(means[1]),
            "mean_blue": float(means[2]),
            "std_red": float(stds[0]),
            "std_green": float(stds[1]),
            "std_blue": float(stds[2]),
            "aspect_ratio": float(width / height),
        }


def scan_dataset(dataset_dir: Path) -> list[dict]:
    """
    Scan a dataset organized into class-specific subdirectories.

    Expected structure:
        dataset/
            cat/
                image1.jpg
            dog/
                image2.jpg
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {dataset_dir}")

    samples = []

    class_dirs = sorted(
        path for path in dataset_dir.iterdir() if path.is_dir()
    )

    for class_dir in class_dirs:
        for image_path in sorted(class_dir.rglob("*")):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                features = extract_features(image_path)

                samples.append({
                    "image_path": str(image_path),
                    "label": class_dir.name,
                    **features,
                })

            except (UnidentifiedImageError, OSError, ValueError) as error:
                print(f"Skipping invalid image {image_path}: {error}")

    return samples



def build_feature_table(samples: list[dict]) -> pd.DataFrame:
    """
    Convert extracted image features into a pandas DataFrame.
    """
    if not samples:
        raise ValueError("No valid images found in the dataset.")

    dataframe = pd.DataFrame(samples)

    required_columns = [
        "image_path",
        "label",
        "mean_red",
        "mean_green",
        "mean_blue",
        "std_red",
        "std_green",
        "std_blue",
        "aspect_ratio",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if dataframe["label"].nunique() < 2:
        raise ValueError(
            "Classification requires at least two classes."
        )

    return dataframe[required_columns]



FEATURE_COLUMNS = [
    "mean_red",
    "mean_green",
    "mean_blue",
    "std_red",
    "std_green",
    "std_blue",
    "aspect_ratio",
]


def prepare_data(
    dataframe: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Separate image features and labels, then split into
    training and testing datasets.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if dataframe["label"].nunique() < 2:
        raise ValueError("At least two classes are required.")

    features = dataframe[FEATURE_COLUMNS]
    labels = dataframe["label"]

    class_counts = labels.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Each class needs at least two samples for stratified splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, random_state: int = 42):
    """
    Train a Random Forest image classifier.
    """
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("Training data cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError("Features and labels must have equal lengths.")

    if y_train.nunique() < 2:
        raise ValueError("Training requires at least two classes.")

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Evaluate a trained classifier on unseen test data.
    """
    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Test data cannot be empty.")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    return {
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_labels": model.classes_.tolist(),
    }


def run_pipeline(dataset_dir: Path, output_dir: Path) -> dict:
    """
    Run the complete image classification pipeline
    and save the evaluation report as JSON.
    """
    samples = scan_dataset(dataset_dir)

    dataframe = build_feature_table(samples)

    X_train, X_test, y_train, y_test = prepare_data(dataframe)

    model = train_model(X_train, y_train)

    results = evaluate_model(model, X_test, y_test)

    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "evaluation_report.json"

    report = {
        "dataset": str(dataset_dir),
        "total_images": len(dataframe),
        "training_images": len(X_train),
        "testing_images": len(X_test),
        "classes": sorted(dataframe["label"].unique().tolist()),
        "features": FEATURE_COLUMNS,
        "model": "RandomForestClassifier",
        **results,
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"Evaluation report saved to: {report_path}")
    print(f"Accuracy: {results['accuracy']:.4f}")

    return report



def main():
    parser = argparse.ArgumentParser(
        description="Image Dataset ML Analyzer"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the image dataset directory",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports"),
        help="Directory for evaluation reports",
    )

    args = parser.parse_args()

    try:
        run_pipeline(args.dataset, args.output)
    except (ValueError, FileNotFoundError, NotADirectoryError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

