
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}


def scan_dataset(root: Path) -> dict[str, list[Path]]:
    """Scan a dataset organized into category directories."""

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {root}"
        )

    categories = {}

    for category_dir in sorted(
        path for path in root.iterdir() if path.is_dir()
    ):
        images = sorted(
            path for path in category_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        categories[category_dir.name] = images

    return categories


def validate_images(
    categories: dict[str, list[Path]]
) -> dict:
    """Validate image files by attempting to decode them."""

    valid_images = []
    invalid_images = []

    for images in categories.values():
        for image_path in images:
            try:
                with Image.open(image_path) as image:
                    image.load()

                valid_images.append(str(image_path))

            except (
                UnidentifiedImageError,
                OSError,
                ValueError
            ):
                invalid_images.append(str(image_path))

    return {
        "valid_count": len(valid_images),
        "invalid_count": len(invalid_images),
        "invalid_images": invalid_images
    }

def generate_report(
    categories: dict[str, list[Path]],
    root: Path
) -> dict:
    """Calculate dataset statistics."""

    total_images = sum(len(images) for images in categories.values())
    
    validation = validate_images(categories)

    format_counts = Counter()
    total_bytes = 0
    category_stats = {}

    for category, images in categories.items():
        for image in images:
            extension = image.suffix.lower()
            format_counts[extension] += 1
            total_bytes += image.stat().st_size

        count = len(images)

        percentage = (
            count / total_images * 100
            if total_images else 0
        )

        category_stats[category] = {
            "image_count": count,
            "percentage": round(percentage, 2)
        }

    return {
        "dataset": str(root),
        "total_categories": len(categories),
        "total_images": total_images,
        "total_size_mb": round(total_bytes / (1024 ** 2), 2),
        "categories": category_stats,
        "formats": dict(sorted(format_counts.items())),
        "empty_categories": [
            name for name, images in categories.items()
            if not images
        ],
        "valid_images": validation["valid_count"],
        "invalid_images": validation["invalid_count"],
        "invalid_image_paths": validation["invalid_images"],
    }


def print_report(report: dict) -> None:
    """Print a readable dataset report."""

    print("=" * 50)
    print("             IMAGE DATASET ANALYSIS")
    print("=" * 50)

    print(f"\nDataset: {report['dataset']}")

    print("\nSUMMARY")
    print("-" * 36)
    print(f"Categories:          {report['total_categories']}")
    print(f"Total images:        {report['total_images']}")
    print(f"Total dataset size:  {report['total_size_mb']} MB")

    print(f"Valid images:        {report['valid_images']}")
    print(f"Invalid images:      {report['invalid_images']}")

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 36)

    for name, stats in report["categories"].items():
        print(
            f"{name:<12} "
            f"{stats['image_count']:>4} images "
            f"{stats['percentage']:>7.2f}%"
        )

    print("\nIMAGE FORMATS")
    print("-" * 36)

    for extension, count in report["formats"].items():
        print(f"{extension:<12} {count}")

    if report["invalid_image_paths"]:
        print("\nINVALID IMAGE FILES")
        print("-" * 36)

        for path in report["invalid_image_paths"]:
            print(path)

    if report["empty_categories"]:
        print("\nWARNINGS")
        for category in report["empty_categories"]:
            print(f"Empty category: {category}")

    if report["total_categories"] == 0:
        print("\nWARNING: No category directories found.")

    print("\n" + "=" * 50)
    print("Analysis completed successfully.")


def main():
    parser = ArgumentParser(
        description="Analyze an image dataset"
    )

    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to the image dataset directory"
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save a JSON report"
    )

    args = parser.parse_args()

    try:
        categories = scan_dataset(args.root)
        report = generate_report(categories, args.root)
    except (FileNotFoundError, OSError) as error:
        parser.error(str(error))

    print_report(report)

    if args.output:
        try:
            args.output.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            args.output.write_text(
                json.dumps(report, indent=4),
                encoding="utf-8"
            )

            print(f"\nJSON report saved to: {args.output}")

        except OSError as error:
            parser.exit(
                1,
                f"Error saving JSON report: {error}\n"
            )

if __name__ == "__main__":
    main()
