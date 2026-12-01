import re

import cv2

from vision import ask_vision
from config import STOP_PHRASES


TEMP_FRAME_PATH = "temp_frame.jpg"


def _clean(text):
    """Lowercase, drop punctuation, collapse spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def handle_command(text, frame, stop_event, detected_labels=None, use_detections=False):
    """
    Decides what a recognised voice command means, and acts on it.

    - exact stop phrase (config.STOP_PHRASES) -> sets stop_event, returns a goodbye message
    - empty / unintelligible                  -> does nothing, returns None
    - anything else                           -> treated as a question about what the camera
                                                 currently sees; the frame (and bounded recent
                                                 history, see vision.py) is sent to Gemini

    Returns the text Jarvis should speak (or None to stay silent).
    """
    cleaned = _clean(text)
    if not cleaned:
        return None

    if cleaned in STOP_PHRASES:
        print("\nStop detected")
        stop_event.set()
        return "Goodbye"

    cv2.imwrite(TEMP_FRAME_PATH, frame)

    extra = ""
    if use_detections and detected_labels:
        extra = "Objects detected by an on-device detector in this frame: " + ", ".join(detected_labels) + "."

    try:
        return ask_vision(TEMP_FRAME_PATH, text, extra)
    except Exception as e:
        print(f"Vision error: {e}")
        return "Sorry, I couldn't process that."
