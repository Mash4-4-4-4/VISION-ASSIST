"""
Prepare a 200-image real-photo VisionAssist detection dataset.

Run:
    python prepare_visionassist_coco_hf.py

Output:
    datasets/samples/det/images/scene_0001.jpg ...
    datasets/samples/det/labels/scene_0001.txt ...
"""

import random
import shutil
import time
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "datasets" / "samples" / "det"
IMAGE_DIR = DATA_ROOT / "images"
LABEL_DIR = DATA_ROOT / "labels"
BACKUP_ROOT = DATA_ROOT / "backup_before_coco"

DATASET_ID = "finedet/coco2017"
SPLIT = "train"
N_IMAGES = 70
SEED = 42

TARGET_NAMES = {
    0: "person",
    56: "chair",
    57: "couch",
    58: "potted plant",
    60: "dining table",
}
TARGET_IDS = set(TARGET_NAMES)


def xywh_to_yolo(box, width, height):
    """Convert absolute-pixel [x, y, width, height] to YOLO format."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None

    x, y, bw, bh = map(float, box)

    if width <= 0 or height <= 0 or bw <= 0 or bh <= 0:
        return None

    cx = (x + bw / 2) / width
    cy = (y + bh / 2) / height
    nw = bw / width
    nh = bh / height

    if not all(0 <= v <= 1 for v in (cx, cy, nw, nh)):
        return None

    return f"{cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def main():
    print("VisionAssist dataset preparation")
    print(f"Dataset: {DATASET_ID}")
    print("Loading dataset in streaming mode...")

    dataset = load_dataset(
        DATASET_ID,
        split=SPLIT,
        streaming=True
    )

    selected = []
    scanned = 0

    # Find 200 images containing at least one target object.
    for row in dataset:
        scanned += 1

        objects = row.get("objects", {})
        boxes = objects.get("bbox", [])
        categories = objects.get("category", [])

        annotations = []

        for box, category in zip(boxes, categories):
            try:
                class_id = int(category)
            except (TypeError, ValueError):
                continue

            if class_id in TARGET_IDS:
                annotations.append((class_id, box))

        if annotations and row.get("image") is not None:
            selected.append((row, annotations))

        if len(selected) >= N_IMAGES:
            break

        if scanned % 1000 == 0:
            print(
                f"Scanned {scanned} images; "
                f"found {len(selected)}/{N_IMAGES}"
            )

    if len(selected) < N_IMAGES:
        raise RuntimeError(
            f"Only found {len(selected)} suitable images. "
            "Check the dataset name, schema, and connection."
        )

    random.Random(SEED).shuffle(selected)

    # Prepare new files separately. Existing data remains untouched
    # until all 200 images and labels have been generated.
    temp_root = ROOT / ".visionassist_hf_tmp"

    if temp_root.exists():
        shutil.rmtree(temp_root)

    temp_images = temp_root / "images"
    temp_labels = temp_root / "labels"

    temp_images.mkdir(parents=True)
    temp_labels.mkdir(parents=True)

    instance_counts = {class_id: 0 for class_id in TARGET_IDS}

    for index, (row, annotations) in enumerate(selected, start=1):
        image = row["image"].convert("RGB")
        width, height = image.size

        filename = f"scene_{index:04d}"
        image_path = temp_images / f"{filename}.jpg"
        label_path = temp_labels / f"{filename}.txt"

        image.save(image_path, format="JPEG", quality=92)

        lines = []

        for class_id, box in annotations:
            normalized = xywh_to_yolo(box, width, height)

            if normalized:
                lines.append(f"{class_id} {normalized}")
                instance_counts[class_id] += 1

        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8"
        )

        if index % 25 == 0:
            print(f"Prepared {index}/{N_IMAGES} images")

    # Verify the generated dataset before replacing existing files.
    generated_images = list(temp_images.glob("*.jpg"))
    generated_labels = list(temp_labels.glob("*.txt"))

    if (
        len(generated_images) != N_IMAGES
        or len(generated_labels) != N_IMAGES
    ):
        shutil.rmtree(temp_root, ignore_errors=True)
        raise RuntimeError(
            f"Expected 200 image/label pairs, got "
            f"{len(generated_images)} images and "
            f"{len(generated_labels)} labels."
        )

    # Back up existing folders.
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    for folder in (IMAGE_DIR, LABEL_DIR):
        if folder.exists() and any(folder.iterdir()):
            backup = BACKUP_ROOT / f"{folder.name}_{timestamp}"
            shutil.move(str(folder), str(backup))
            print(f"Backup created: {backup}")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    for file in generated_images:
        shutil.move(str(file), str(IMAGE_DIR / file.name))

    for file in generated_labels:
        shutil.move(str(file), str(LABEL_DIR / file.name))

    shutil.rmtree(temp_root, ignore_errors=True)

    attribution = f"""VisionAssist benchmark dataset

Source: https://huggingface.co/datasets/{DATASET_ID}
Split: {SPLIT}

Target categories:
0 = person
56 = chair
57 = couch
58 = potted plant
60 = dining table

Images and annotations were exported together from the same dataset.
Review the dataset card and applicable licensing terms before redistribution.
This benchmark should be supplemented with images representative of the
actual environments where VisionAssist will be used.
"""

    (DATA_ROOT / "COCO_ATTRIBUTION.txt").write_text(
        attribution,
        encoding="utf-8"
    )

    print("\nDATASET READY")
    print(f"Images: {len(list(IMAGE_DIR.glob('*.jpg')))}")
    print(f"Labels: {len(list(LABEL_DIR.glob('*.txt')))}")

    print("\nAnnotated object instances:")
    for class_id, name in sorted(TARGET_NAMES.items()):
        print(f"{name} (class {class_id}): {instance_counts[class_id]}")

    print("\nNext, run:")
    print(
        "python eval_detection.py "
        "--root datasets/samples/det --classes 0 56 57 58 60 --conf 0.25"
    )


if __name__ == "__main__":
    main()