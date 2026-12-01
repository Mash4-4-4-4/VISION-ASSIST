"""Detection precision / recall from raw TP/FP/FN counts (the exact definitions used in Equation 1).
Folder layout (YOLO format, e.g. exported from Roboflow / CVAT / LabelImg):
   datasets/samples/det/images/*.jpg      datasets/samples/det/labels/*.txt   (class cx cy w h, normalised; class ids = COCO ids for yolov8n.pt)
Usage:  python eval_detection.py --root datasets/samples/det --classes 0 56 57 58 60 --conf 0.25
Annotate EVERY instance of the evaluated classes in every image, otherwise correct detections are counted as false positives.
COCO ids: 0 person, 1 bicycle, 2 car, 9 traffic light, 11 stop sign, 13 bench, 56 chair, 57 couch, 58 potted plant, 60 dining table, 62 tv.
yolov8n.pt (COCO) has NO 'step' or 'door' class -- do not claim hazard results for them unless you fine-tune (see README).
Add --map to also run Ultralytics' own validator for mAP@0.5 and mAP@0.5:0.95 (needs --data data.yaml)."""
import argparse, csv, glob, json, os
from collections import defaultdict
from common import match_detections, prf



def read_labels(path):
    out = defaultdict(list)

    if not os.path.exists(path):
        print(f"Warning: annotation file not found: {path}")
        return out

    with open(path, "rb") as file:
        raw = file.read()

    # Detect common Unicode byte-order marks.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        # YOLO labels should normally be plain ASCII-compatible text.
        text = raw.decode("utf-8", errors="replace")

    for line_number, line in enumerate(text.splitlines(), start=1):
        p = line.split()

        if not p:
            continue

        if len(p) < 5:
            print(f"Skipping malformed label: {path}:{line_number}")
            continue

        try:
            c = int(p[0])
            cx, cy, w, h = map(float, p[1:5])

            if not (0 <= cx <= 1 and 0 <= cy <= 1
                    and 0 < w <= 1 and 0 < h <= 1):
                print(f"Skipping invalid box: {path}:{line_number}")
                continue

            out[c].append((
                cx - w / 2,
                cy - h / 2,
                cx + w / 2,
                cy + h / 2
            ))

        except ValueError:
            print(f"Skipping invalid annotation: {path}:{line_number}")

    return out



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--classes", type=int, nargs="+", required=True); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a detection as correctly localised")
    ap.add_argument("--beta", type=float, default=2.0, help="F-beta; beta>1 weights recall (missed hazards) more")
    ap.add_argument("--map", action="store_true"); ap.add_argument("--data", default="")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model); names = model.names
    counts = {c: [0, 0, 0] for c in a.classes}
    files = sorted(sum([glob.glob(os.path.join(a.root, "images", e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))
    for f in files:
        gt = read_labels(os.path.join(a.root, "labels", os.path.splitext(os.path.basename(f))[0] + ".txt"))
        r = model.predict(f, conf=a.conf, classes=a.classes, verbose=False)[0]
        pr = defaultdict(list)
        for box, cls, cf in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            pr[int(cls)].append((cf, box))
        for c in a.classes:
            tp, fp, fn = match_detections(pr[c], gt[c], a.iou)
            counts[c][0] += tp; counts[c][1] += fp; counts[c][2] += fn
    rows = []
    for c, (tp, fp, fn) in counts.items():
        p, rc, fb = prf(tp, fp, fn, a.beta)
        rows.append({"class": names[c], "images": len(files), "TP": tp, "FP": fp, "FN": fn, "precision": round(p, 3), "recall": round(rc, 3), f"F{a.beta:g}": round(fb, 3)})
    T = [sum(v[i] for v in counts.values()) for i in range(3)]
    p, rc, fb = prf(*T, a.beta)
    rows.append({"class": "ALL (micro)", "images": len(files), "TP": T[0], "FP": T[1], "FN": T[2], "precision": round(p, 3), "recall": round(rc, 3), f"F{a.beta:g}": round(fb, 3)})
    os.makedirs("results", exist_ok=True)
    with open("results/detection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)
    print(f"settings: conf={a.conf}, match IoU>={a.iou}, model={a.model}, n_images={len(files)}")
    if a.map:
        m = model.val(data=a.data, classes=a.classes, verbose=False)
        print(json.dumps({"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}))

if __name__ == "__main__":
    main()
