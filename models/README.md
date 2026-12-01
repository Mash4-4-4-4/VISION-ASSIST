# Model files

The desktop app uses YOLOv8n weights at `backend/app/yolov8n.pt`. Keep this file beside `detector.py`; `ObjectDetector` loads the default filename relative to the process working directory, so launch the app from `backend/app` as documented in the root README.

The wake-word package may download its own model on first use. Do not commit additional model weights unless their redistribution terms permit it. Record the source, version, and checksum for any replacement weights here.
