# Architecture

## Runtime

`backend/app/main.py` starts the Windows desktop application. `app.py` coordinates camera capture, wake-word listening, command handling, and speech output. `camera.py` reads frames, `wakeword.py` detects the activation phrase, `commands.py` routes recognized questions, `vision.py` calls Gemini, `detector.py` wraps local YOLO inference, and `tts.py` speaks responses. `config.py` holds runtime settings. `yolov8n.pt` stays beside these modules.

## Data flow

Camera frames can be inspected locally by YOLO. Spoken questions are recognized through Google's online SpeechRecognition service, and the question plus a frame is sent to Gemini. API credentials are loaded from environment variables or `.env`.
