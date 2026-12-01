"""
Prepare a 200-image real-photo VisionAssist detection benchmark from COCO 2017 val.

Run from the VisionAssist project root:
    python prepare_visionassist_coco.py

Creates/replaces:
    datasets/samples/det/images/scene_0001.jpg ... scene_0200.jpg
    datasets/samples/det/labels/scene_0001.txt ... scene_0200.txt
    datasets/samples/det/COCO_ATTRIBUTION.txt

Target classes and YOLO COCO model IDs:
    0 person, 56 chair, 57 couch, 58 potted plant, 60 dining table

This downloads only the selected images, not the full 1 GB COCO archive.
COCO 2017 validation images are real photographs with official annotations.
Internet access is required. The script preserves a backup of existing folders.
"""
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "datasets" / "samples" / "det"
IMAGE_DIR = DATA_ROOT / "images"
LABEL_DIR = DATA_ROOT / "labels"
BACKUP_ROOT = DATA_ROOT / "backup_before_coco"
ANNOTATION_URL = (
    "https://huggingface.co/datasets/merve/coco/resolve/main/"
    "annotations/instances_val2017.json"
)
IMAGE_URL = "https://images.cocodataset.org/val2017/{image_id:012d}.jpg"
TARGET_CATEGORY_IDS = {1: 0, 62: 56, 63: 57, 64: 58, 67: 60}
TARGET_NAMES = {
    0: "person",
    56: "chair",
    57: "couch",
    58: "potted plant",
    60: "dining table",
}
SEED = 42
N_IMAGES = 70


def download(url, destination, attempts=3):
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "VisionAssist-dataset-preparer/1.0"}
            )
            with urllib.request.urlopen(req, timeout=90) as response, destination.open("wb") as out:
                shutil.copyfileobj(response, out)
            if destination.stat().st_size == 0:
                raise RuntimeError("Downloaded file is empty")
            return
        except Exception as exc:
            last_error = exc
            if destination.exists():
                destination.unlink()
            print(f"Download attempt {attempt}/{attempts} failed: {exc}")
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}: {last_error}")


def xywh_to_yolo(box, width, height):
    x, y, w, h = box
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        return None
    cx = (x + w / 2.0) / width
    cy = (y + h / 2.0) / height
    nw = w / width
    nh = h / height
    # Clamp slight annotation rounding excursions to valid normalized bounds.
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    nw = min(max(nw, 0.0), 1.0)
    nh = min(max(nh, 0.0), 1.0)
    return f"{cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def main():
    print("VisionAssist real-photo benchmark builder")
    print("Source: COCO 2017 validation set (official instance annotations)")
    print("This will replace datasets/samples/det/images and datasets/samples/det/labels after backing them up.")

    if IMAGE_DIR.exists() or LABEL_DIR.exists():
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for folder in (IMAGE_DIR, LABEL_DIR):
            if folder.exists() and any(folder.iterdir()):
                backup = BACKUP_ROOT / f"{folder.name}_{stamp}"
                shutil.move(str(folder), str(backup))
                print(f"Backed up {folder} to {backup}")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / ".visionassist_dataset_tmp"
    tmp_dir.mkdir(exist_ok=True)
    annotation_path = tmp_dir / "instances_val2017.json"

    if not annotation_path.exists() or annotation_path.stat().st_size < 1_000_000:
        print("Downloading COCO validation annotations (~20 MB)...")
        download(ANNOTATION_URL, annotation_path)

    print("Reading official annotations...")
    with annotation_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    annotations_by_image = {}
    image_class_coverage = {}
    for ann in coco["annotations"]:
        category_id = ann.get("category_id")
        image_id = ann.get("image_id")
        if category_id not in TARGET_CATEGORY_IDS or image_id not in images:
            continue
        if ann.get("iscrowd", 0):
            continue
        annotations_by_image.setdefault(image_id, []).append(ann)
        image_class_coverage.setdefault(image_id, set()).add(TARGET_CATEGORY_IDS[category_id])

    candidates = list(annotations_by_image.keys())
    rng = random.Random(SEED)
    rng.shuffle(candidates)

    # Greedy class-aware selection: first favour images containing less common target classes,
    # then fill the remainder with shuffled eligible images.
    counts = {class_id: 0 for class_id in TARGET_NAMES}
    selected = []
    remaining = set(candidates)
    while remaining and len(selected) < N_IMAGES:
        best_id = max(
            remaining,
            key=lambda image_id: sum(
                1.0 / (1 + counts[c]) for c in image_class_coverage.get(image_id, set())
            ),
        )
        selected.append(best_id)
        remaining.remove(best_id)
        for class_id in image_class_coverage.get(best_id, set()):
            counts[class_id] += 1

    if len(selected) < N_IMAGES:
        raise RuntimeError(f"Only found {len(selected)} eligible images; expected {N_IMAGES}.")

    print(f"Selected {len(selected)} images. Downloading photographs and writing labels...")
    total_instances = {class_id: 0 for class_id in TARGET_NAMES}
    failed = []
    for index, image_id in enumerate(selected, start=1):
        image_info = images[image_id]
        filename = f"scene_{index:04d}.jpg"
        image_path = IMAGE_DIR / filename
        label_path = LABEL_DIR / f"scene_{index:04d}.txt"
        url = IMAGE_URL.format(image_id=image_id)

        try:
            download(url, image_path)
        except Exception as exc:
            failed.append((index, image_id, str(exc)))
            continue

        width = image_info["width"]
        height = image_info["height"]
        rows = []
        for ann in annotations_by_image.get(image_id, []):
            category_id = ann["category_id"]
            class_id = TARGET_CATEGORY_IDS[category_id]
            normalized = xywh_to_yolo(ann["bbox"], width, height)
            if normalized is not None:
                rows.append(f"{class_id} {normalized}")
                total_instances[class_id] += 1
        label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    # If any downloads failed, remove incomplete pairs and report rather than pretending there are 200.
    if failed:
        print(f"\nERROR: {len(failed)} image downloads failed.")
        for index, image_id, error in failed[:10]:
            print(f"  scene_{index:04d} (COCO id {image_id}): {error}")
        print("Please rerun the script. Existing successfully downloaded files are retained.")
        sys.exit(1)

    attribution = """VisionAssist detection benchmark source and attribution

Images and annotations: Microsoft COCO 2017 validation set.
Project: https://cocodataset.org/
Official image archive: http://images.cocodataset.org/zips/val2017.zip
Official annotation archive: http://images.cocodataset.org/annotations/annotations_trainval2017.zip

The script downloads individual images and converts official COCO bounding boxes
for these categories into YOLO text labels:
person (COCO category 1 -> YOLO model class 0)
chair (62 -> 56)
couch (63 -> 57)
potted plant (64 -> 58)
dining table (67 -> 60)

Use this dataset in accordance with COCO's terms and attribution requirements.
This is a public benchmark subset, not a custom dataset collected from the user's
own target environment. It should be complemented with locally representative
images before making real-world safety or accessibility claims.
"""
    (DATA_ROOT / "COCO_ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")

    print("\nDATASET READY")
    print(f"Images: {len(list(IMAGE_DIR.glob('*.jpg')))}")
    print(f"Labels: {len(list(LABEL_DIR.glob('*.txt')))}")
    print("Target instances in the generated labels:")
    for class_id, name in TARGET_NAMES.items():
        print(f"  {name} (class {class_id}): {total_instances[class_id]}")
    print(f"Images folder: {IMAGE_DIR}")
    print(f"Labels folder: {LABEL_DIR}")
    print("\nNext command:")
    print("python eval_detection.py --root datasets/samples/det --classes 0 56 57 58 60 --conf 0.25")


if __name__ == "__main__":
    main()
