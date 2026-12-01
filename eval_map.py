
from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets" / "samples" / "det"
OUTPUT = ROOT / "datasets" / "samples" / "det_map_eval"

# Original YOLOv8 COCO class IDs -> contiguous evaluation IDs
CLASS_MAP = {
    0: 0,    # person
    56: 1,   # chair
    57: 2,   # couch
    58: 3,   # potted plant
    60: 4,   # dining table
}

CLASS_NAMES = {
    0: "person",
    1: "chair",
    2: "couch",
    3: "potted plant",
    4: "dining table",
}


def main():
    images = SOURCE / "images"
    labels = SOURCE / "labels"

    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError("Expected datasets/samples/det/images and datasets/samples/det/labels.")

    image_files = sorted(
        p for p in images.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_files:
        raise RuntimeError("No images found.")

    missing = [
        p.name for p in image_files
        if not (labels / f"{p.stem}.txt").is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing annotation files: {missing[:10]}")

    # Refuse to overwrite an earlier evaluation copy.
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Rename or remove that folder "
            "after checking its contents, then rerun."
        )

    eval_images = OUTPUT / "images"
    eval_labels = OUTPUT / "labels"
    eval_images.mkdir(parents=True)
    eval_labels.mkdir(parents=True)

    try:
        for image in image_files:
            shutil.copy2(image, eval_images / image.name)

            source_label = labels / f"{image.stem}.txt"
            converted = []

            for line_no, line in enumerate(
                source_label.read_text(encoding="utf-8-sig").splitlines(), 1
            ):
                if not line.strip():
                    continue

                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(
                        f"Malformed label: {source_label}:{line_no}"
                    )

                old_id = int(parts[0])
                if old_id not in CLASS_MAP:
                    raise ValueError(
                        f"Unexpected class ID {old_id} in {source_label}"
                    )

                converted.append(
                    " ".join([str(CLASS_MAP[old_id]), *parts[1:]])
                )

            (eval_labels / source_label.name).write_text(
                "\n".join(converted) + ("\n" if converted else ""),
                encoding="utf-8",
            )

        config = {
            "path": str(OUTPUT.resolve()),
            "train": "images",
            "val": "images",
            "names": CLASS_NAMES,
        }

        config_path = OUTPUT / "data.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        print(f"Images copied: {len(image_files)}")
        print(f"Labels copied: {len(image_files)}")
        print(f"Evaluation dataset: {OUTPUT}")
        print("Original dataset was not modified.")
        print("\nRunning Ultralytics validation...")

        model = YOLO("yolov8n.pt")
        metrics = model.val(
            data=str(config_path),
            split="val",
            imgsz=640,
            batch=4,
            conf=0.001,
            iou=0.6,
            plots=True,
            project=str(ROOT / "runs" / "map_eval"),
            name="yolov8n_70_images",
            exist_ok=False,
        )

        print("\n=== mAP RESULTS ===")
        print(f"Images evaluated: {len(image_files)}")
        print(f"mAP@0.5: {float(metrics.box.map50):.4f}")
        print(f"mAP@0.5:0.95: {float(metrics.box.map):.4f}")

        print("\nPer-class AP@0.5:0.95:")
        for class_id, ap in zip(
            metrics.box.ap_class_index, metrics.box.ap
        ):
            print(f"{CLASS_NAMES[int(class_id)]}: {float(ap):.4f}")

        print(
            "\nCaution: validation uses the same 70 images used to prepare "
            "this benchmark subset. These are descriptive benchmark results, "
            "not independent test-set performance."
        )

    except Exception:
        print(
            "\nEvaluation failed. The original datasets/samples/det dataset remains "
            "untouched. Inspect the error before retrying."
        )
        raise


if __name__ == "__main__":
    main()
