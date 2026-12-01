
from pathlib import Path
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets" / "samples" / "det"

TARGET_CLASSES = {
    0: "person",
    56: "chair",
    57: "couch",
    58: "potted plant",
    60: "dining table",
}


def main():
    images = SOURCE / "images"
    labels = SOURCE / "labels"

    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(
            "Expected datasets/samples/det/images and datasets/samples/det/labels."
        )

    image_files = sorted(
        p for p in images.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_files:
        raise RuntimeError("No images found.")

    # Validate annotations without changing their class IDs.
    for image in image_files:
        label_file = labels / f"{image.stem}.txt"

        if not label_file.is_file():
            raise FileNotFoundError(f"Missing labels: {label_file}")

        for line_no, line in enumerate(
            label_file.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Malformed annotation: {label_file}:{line_no}"
                )

            class_id = int(parts[0])

            if class_id not in TARGET_CLASSES:
                raise ValueError(
                    f"Unexpected class ID {class_id} in "
                    f"{label_file}:{line_no}"
                )

    # Preserve the model's original COCO class IDs.
    # Fill all intermediate IDs so the class mapping stays aligned.
    names = [
        f"unused_class_{i}" for i in range(80)
    ]

    for class_id, name in TARGET_CLASSES.items():
        names[class_id] = name

    config = {
        "path": str(SOURCE.resolve()),
        "train": "images",
        "val": "images",
        "names": names,
    }

    config_path = ROOT / "datasets" / "samples" / "det_map_fixed.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    print(f"Images to evaluate: {len(image_files)}")
    print("Ground-truth class IDs preserved.")
    print("Original dataset and labels will not be modified.")
    print("\nRunning validation...")

    model = YOLO("yolov8n.pt")

    metrics = model.val(
        data=str(config_path),
        split="val",
        classes=list(TARGET_CLASSES.keys()),
        imgsz=640,
        batch=4,
        conf=0.001,
        iou=0.6,
        plots=True,
        project=str(ROOT / "runs" / "map_eval_fixed"),
        name="yolov8n_70_images",
        exist_ok=False,
    )

    print("\n=== CORRECTED mAP RESULTS ===")
    print(f"Images evaluated: {len(image_files)}")
    print(f"mAP@0.5: {float(metrics.box.map50):.4f}")
    print(f"mAP@0.5:0.95: {float(metrics.box.map):.4f}")

    print("\nPer-class AP@0.5:0.95:")
    for class_id, ap in zip(
        metrics.box.ap_class_index, metrics.box.ap
    ):
        class_name = TARGET_CLASSES.get(
            int(class_id), f"class {int(class_id)}"
        )
        print(f"{class_name}: {float(ap):.4f}")

    print(
        "\nIMPORTANT: these images are also the dataset used for "
        "this evaluation, so report the scores as in-sample "
        "benchmark results, not independent test performance."
    )


if __name__ == "__main__":
    main()
