
from pathlib import Path
from main import scan_dataset, generate_report, validate_images

from PIL import Image


import pytest



def create_image(path: Path):
    """Create an empty file with an image extension for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_scan_dataset_counts_categories_and_images(tmp_path):
    create_image(tmp_path / "cat" / "cat1.jpg")
    create_image(tmp_path / "cat" / "cat2.png")
    create_image(tmp_path / "dog" / "dog1.jpeg")

    result = scan_dataset(tmp_path)

    assert len(result) == 2
    assert len(result["cat"]) == 2
    assert len(result["dog"]) == 1


def test_scan_dataset_ignores_non_image_files(tmp_path):
    create_image(tmp_path / "cat" / "cat1.jpg")
    (tmp_path / "cat" / "notes.txt").write_text("not an image")

    result = scan_dataset(tmp_path)

    assert len(result["cat"]) == 1


def test_scan_dataset_rejects_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        scan_dataset(missing)


def test_scan_dataset_rejects_file_instead_of_directory(tmp_path):
    file_path = tmp_path / "not_a_directory"
    file_path.write_text("test")

    with pytest.raises(FileNotFoundError):
        scan_dataset(file_path)


def test_scan_dataset_returns_empty_result_for_empty_directory(tmp_path):
    result = scan_dataset(tmp_path)

    assert result == {}


def test_generate_report_counts_image_formats(tmp_path):
    create_image(tmp_path / "cat" / "cat1.jpg")
    create_image(tmp_path / "cat" / "cat2.png")
    create_image(tmp_path / "dog" / "dog1.jpg")

    categories = scan_dataset(tmp_path)
    report = generate_report(categories, tmp_path)

    assert report["total_images"] == 3
    assert report["formats"][".jpg"] == 2
    assert report["formats"][".png"] == 1


def test_generate_report_calculates_category_percentages(tmp_path):
    create_image(tmp_path / "cat" / "cat1.jpg")
    create_image(tmp_path / "cat" / "cat2.jpg")
    create_image(tmp_path / "dog" / "dog1.jpg")

    categories = scan_dataset(tmp_path)
    report = generate_report(categories, tmp_path)

    assert report["categories"]["cat"]["percentage"] == 66.67
    assert report["categories"]["dog"]["percentage"] == 33.33


def test_generate_report_detects_empty_categories(tmp_path):
    (tmp_path / "cat").mkdir()
    create_image(tmp_path / "dog" / "dog1.jpg")

    categories = scan_dataset(tmp_path)
    report = generate_report(categories, tmp_path)

    assert report["empty_categories"] == ["cat"]


def test_generate_report_calculates_dataset_size(tmp_path):
    image = tmp_path / "cat" / "cat1.jpg"
    create_image(image)
    image.write_bytes(b"x" * 1024)

    categories = scan_dataset(tmp_path)
    report = generate_report(categories, tmp_path)

    assert report["total_size_mb"] == round(1024 / (1024 ** 2), 2)

def test_validate_images_accepts_real_image(tmp_path):
    image_path = tmp_path / "cat" / "cat1.jpg"
    image_path.parent.mkdir(parents=True)

    Image.new("RGB", (100, 100)).save(image_path)

    categories = {"cat": [image_path]}

    result = validate_images(categories)

    assert result["valid_count"] == 1
    assert result["invalid_count"] == 0


def test_validate_images_rejects_fake_image(tmp_path):
    fake_image = tmp_path / "cat" / "fake.jpg"
    fake_image.parent.mkdir(parents=True)
    fake_image.write_text("This is not an image")

    categories = {"cat": [fake_image]}

    result = validate_images(categories)

    assert result["valid_count"] == 0
    assert result["invalid_count"] == 1


def test_scan_dataset_finds_nested_images(tmp_path):
    create_image(
        tmp_path / "cat" / "train" / "cat1.jpg"
    )

    result = scan_dataset(tmp_path)

    assert len(result["cat"]) == 1

def test_scan_dataset_accepts_uppercase_extensions(tmp_path):
    create_image(tmp_path / "cat" / "cat1.JPG")

    result = scan_dataset(tmp_path)

    assert len(result["cat"]) == 1

def test_validate_images_handles_mixed_images(tmp_path):
    valid_image = tmp_path / "cat" / "valid.jpg"
    fake_image = tmp_path / "cat" / "fake.jpg"

    valid_image.parent.mkdir(parents=True)

    Image.new("RGB", (100, 100)).save(valid_image)
    fake_image.write_text("Not a real image")

    categories = {
        "cat": [valid_image, fake_image]
    }

    result = validate_images(categories)

    assert result["valid_count"] == 1
    assert result["invalid_count"] == 1
    assert str(fake_image) in result["invalid_images"]

def test_generate_report_handles_zero_images(tmp_path):
    (tmp_path / "cat").mkdir()

    categories = scan_dataset(tmp_path)
    report = generate_report(categories, tmp_path)

    assert report["total_images"] == 0
    assert report["categories"]["cat"]["percentage"] == 0
    assert report["valid_images"] == 0
    assert report["invalid_images"] == 0