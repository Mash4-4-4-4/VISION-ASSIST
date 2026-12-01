from ultralytics import YOLO


class ObjectDetector:
    """YOLOv8n wrapper. Create ONE instance and reuse it (loading the model is slow)."""

    def __init__(self, weights="yolov8n.pt"):
        self.model = YOLO(weights)

    def detect(self, frame, annotate=False):
        """Returns (annotated_frame_or_None, results). Plotting is skipped unless annotate=True
        because drawing boxes on every frame adds avoidable delay."""
        results = self.model(frame, verbose=False)
        annotated = results[0].plot() if annotate else None
        return annotated, results

    def labels(self, results, min_conf=0.40):
        """Distinct class names detected above min_conf, e.g. ['chair', 'person']."""
        r = results[0]
        names = r.names
        found = []
        for cls, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if conf >= min_conf and names[int(cls)] not in found:
                found.append(names[int(cls)])
        return found
