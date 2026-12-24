
import numpy as np
from PIL import Image

from main import (scan_dataset, 
                  extract_features, 
                  build_feature_table, 
                  prepare_data, 
                  train_model, evaluate_model)


def test_extract_features_from_red_image(tmp_path):
    image_path = tmp_path / "red_image.png"

    # Create a 10 × 20 solid-red RGB image.
    image = Image.new("RGB", (10, 20), color=(255, 0, 0))
    image.save(image_path)

    features = extract_features(image_path)

    assert features["mean_red"] == 255.0
    assert features["mean_green"] == 0.0
    assert features["mean_blue"] == 0.0

    assert features["std_red"] == 0.0
    assert features["std_green"] == 0.0
    assert features["std_blue"] == 0.0

    assert features["aspect_ratio"] == 0.5


def test_extract_features_from_mixed_color_image(tmp_path):
    image_path = tmp_path / "mixed.png"

    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    image.save(image_path)

    features = extract_features(image_path)

    assert features["mean_red"] == 127.5
    assert features["mean_green"] == 0.0
    assert features["mean_blue"] == 127.5


def test_extract_features_rejects_invalid_image(tmp_path):
    image_path = tmp_path / "invalid.png"
    image_path.write_text("This is not a valid image.")

    from PIL import UnidentifiedImageError

    try:
        extract_features(image_path)
        assert False, "Expected an image decoding error"
    except (UnidentifiedImageError, OSError):
        pass


def test_scan_dataset_discovers_images_by_class(tmp_path):
    dataset = tmp_path / "dataset"

    cat_dir = dataset / "cat"
    dog_dir = dataset / "dog"

    cat_dir.mkdir(parents=True)
    dog_dir.mkdir(parents=True)

    Image.new("RGB", (10, 10), (255, 0, 0)).save(
        cat_dir / "cat1.png"
    )
    Image.new("RGB", (10, 10), (0, 255, 0)).save(
        dog_dir / "dog1.png"
    )

    samples = scan_dataset(dataset)

    assert len(samples) == 2

    labels = {sample["label"] for sample in samples}

    assert labels == {"cat", "dog"}


def test_scan_dataset_ignores_non_image_files(tmp_path):
    dataset = tmp_path / "dataset"
    cat_dir = dataset / "cat"
    cat_dir.mkdir(parents=True)

    Image.new("RGB", (10, 10)).save(cat_dir / "cat.png")

    (cat_dir / "notes.txt").write_text("Not an image")

    samples = scan_dataset(dataset)

    assert len(samples) == 1
    assert samples[0]["label"] == "cat"


def test_build_feature_table_creates_expected_columns():
    samples = [
        {
            "image_path": "cat/cat1.png",
            "label": "cat",
            "mean_red": 100.0,
            "mean_green": 50.0,
            "mean_blue": 25.0,
            "std_red": 10.0,
            "std_green": 5.0,
            "std_blue": 2.0,
            "aspect_ratio": 1.0,
        },
        {
            "image_path": "dog/dog1.png",
            "label": "dog",
            "mean_red": 50.0,
            "mean_green": 100.0,
            "mean_blue": 25.0,
            "std_red": 5.0,
            "std_green": 10.0,
            "std_blue": 2.0,
            "aspect_ratio": 1.5,
        },
    ]

    dataframe = build_feature_table(samples)

    assert len(dataframe) == 2
    assert "label" in dataframe.columns
    assert "mean_red" in dataframe.columns
    assert "aspect_ratio" in dataframe.columns


def test_build_feature_table_rejects_empty_samples():
    import pytest

    with pytest.raises(ValueError):
        build_feature_table([])


def test_prepare_data_splits_dataset():
    import pandas as pd

    samples = []

    for label in ["cat", "dog"]:
        for index in range(10):
            samples.append({
                "image_path": f"{label}/{index}.png",
                "label": label,
                "mean_red": float(index),
                "mean_green": 50.0,
                "mean_blue": 25.0,
                "std_red": 10.0,
                "std_green": 5.0,
                "std_blue": 2.0,
                "aspect_ratio": 1.0,
            })

    dataframe = build_feature_table(samples)

    X_train, X_test, y_train, y_test = prepare_data(dataframe)

    assert len(X_train) == 16
    assert len(X_test) == 4
    assert len(y_train) == 16
    assert len(y_test) == 4

    assert set(y_train) == {"cat", "dog"}
    assert set(y_test) == {"cat", "dog"}


def test_train_model_learns_training_data():
    samples = []

    for label, base_value in [("cat", 20.0), ("dog", 200.0)]:
        for index in range(10):
            samples.append({
                "image_path": f"{label}/{index}.png",
                "label": label,
                "mean_red": base_value + index,
                "mean_green": base_value,
                "mean_blue": base_value,
                "std_red": 10.0,
                "std_green": 5.0,
                "std_blue": 2.0,
                "aspect_ratio": 1.0,
            })

    dataframe = build_feature_table(samples)
    X_train, X_test, y_train, y_test = prepare_data(dataframe)

    model = train_model(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({"cat", "dog"})


def test_evaluate_model_returns_metrics():
    samples = []

    for label, base_value in [("cat", 20.0), ("dog", 200.0)]:
        for index in range(10):
            samples.append({
                "image_path": f"{label}/{index}.png",
                "label": label,
                "mean_red": base_value + index,
                "mean_green": base_value,
                "mean_blue": base_value,
                "std_red": 10.0,
                "std_green": 5.0,
                "std_blue": 2.0,
                "aspect_ratio": 1.0,
            })

    dataframe = build_feature_table(samples)

    X_train, X_test, y_train, y_test = prepare_data(dataframe)

    model = train_model(X_train, y_train)

    results = evaluate_model(model, X_test, y_test)

    assert 0.0 <= results["accuracy"] <= 1.0
    assert "classification_report" in results
    assert "confusion_matrix" in results
    assert len(results["confusion_matrix"]) == 2
    assert results["class_labels"] == ["cat", "dog"]

def test_run_pipeline_creates_evaluation_report(tmp_path):
    from main import run_pipeline

    dataset_dir = tmp_path / "dataset"
    output_dir = tmp_path / "reports"

    for class_name, color in [
        ("class_a", (220, 40, 40)),
        ("class_b", (40, 40, 220)),
    ]:
        class_dir = dataset_dir / class_name
        class_dir.mkdir(parents=True)

        for i in range(10):
            image = Image.new("RGB", (64, 64), color)
            image.save(class_dir / f"image_{i}.png")

    report = run_pipeline(dataset_dir, output_dir)

    assert report["total_images"] == 20
    assert report["training_images"] == 16
    assert report["testing_images"] == 4
    assert report["accuracy"] >= 0.0
    assert (output_dir / "evaluation_report.json").exists()