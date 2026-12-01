# Vision Assist

Vision Assist is a Windows desktop prototype that watches a local camera, listens for the wake phrase “Hey Jarvis,” and sends spoken questions with a camera frame to Google Gemini. It also runs YOLOv8n locally. Speech recognition uses Google's online SpeechRecognition service, so audio is sent to Google; each question sends an image and text to Gemini.

## Repository layout

```text
backend/app/       Desktop application and bundled YOLO weights
 datasets/samples/ Evaluation datasets (local; ignored by Git)
 tests/             Test and evaluation support
 results/           Evaluation outputs and summaries
 models/            Model setup notes (weights stay beside the app)
 docs/              Architecture, methodology, and evaluation notes
 *.py               Existing research, evaluation, and preparation scripts
```

The desktop application remains in `backend/app`, preserving its module imports and the model path beside the app. Existing research scripts remain at the repository root so their invocation and root-relative output paths continue to work. Evaluation data has moved from `data/` to `datasets/samples/`; the scripts and YOLO YAML files use the new location.

## Run locally on Windows

Prerequisites: 64-bit Python 3.10 or 3.11, a working microphone and camera, and a Gemini API key. PyAudio may require a prebuilt Windows wheel if pip cannot build it. The first startup may download model/runtime files.

```powershell
cd backend/app
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item ..\..\.env.example .env
notepad .env
python main.py
```

Set `GEMINI_API_KEY` in `.env`; do not commit or share it. To stop the app, say “stop” or press `q` in the camera window.

## Data and evaluation

The local sample datasets live in `datasets/samples/` and remain ignored by Git because they can contain licensed or personal material. See [datasets/samples/README.md](datasets/samples/README.md) for contents and path conventions. Evaluation outputs go to `results/`. Research scripts are retained at the root for backward-compatible commands; see [docs/evaluation.md](docs/evaluation.md).

## Deployment notes

This version runs on the Windows computer that owns the camera and microphone. Cloud app hosts do not provide this program with access to your personal camera or microphone. Keep the repository private if it contains private material. Gemini API access and quotas can change; check Google's current pricing before relying on free usage.

See [docs/architecture.md](docs/architecture.md) and [docs/methodology.md](docs/methodology.md) for project details.
