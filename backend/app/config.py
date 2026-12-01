import os
from dotenv import load_dotenv

load_dotenv()

# Secret: comes from the .env file / environment variable. Never hard-code it.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---- Settings (change here, not inside the other files) ----
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Voice commands that end the session. The WHOLE phrase must match (after lowercasing and
# removing punctuation), so questions like "is that a stop sign?" no longer quit the app.
STOP_PHRASES = {"stop", "stop jarvis", "goodbye", "good bye"}

# Conversation history: number of previous question/answer pairs sent with each new question.
# 0 turns it off (every question is then independent). Text only; images are not stored.
HISTORY_TURNS = 4

# Object detection (YOLOv8n): run on every Nth camera frame to keep the video smooth.
DETECT_EVERY = 5
DETECT_MIN_CONF = 0.40

# If True, labels of objects found by YOLO are added to the question sent to Gemini.
# Default False = detector runs but its output is not used (describe it that way in the chapter).
USE_DETECTIONS_IN_PROMPT = False
