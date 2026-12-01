import threading
import queue

import cv2

from wakeword import wait_for_jarvis, listen_for_commands
from camera import Camera
from tts import speak
from commands import handle_command
from detector import ObjectDetector
from config import DETECT_EVERY, DETECT_MIN_CONF, USE_DETECTIONS_IN_PROMPT


print("================================")
print("        VISION ASSIST")
print("================================")


# Wait until the user says "Hey Jarvis"
wait_for_jarvis()

print("Opening camera...")
camera = Camera()
if not camera.cap.isOpened():
    speak("I could not open the camera.")
    raise SystemExit(1)

# Load the detector ONCE (loading the model every frame made the app very slow).
detector = ObjectDetector()
latest_labels = []

speak("How can I help you?")

# Listen in the background for voice commands
stop_event = threading.Event()
command_queue = queue.Queue()
stop_background_listener = listen_for_commands(command_queue)

frame_count = 0
while True:

    if stop_event.is_set():
        break

    success, frame = camera.read()
    if not success:
        break

    # Run object detection on every Nth frame and remember the latest labels.
    frame_count += 1
    if frame_count % DETECT_EVERY == 0:
        _, results = detector.detect(frame)
        latest_labels = detector.labels(results, DETECT_MIN_CONF)

    cv2.imshow("Jarvis", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # Process any command heard since the last frame
    if not command_queue.empty():
        text = command_queue.get()
        response = handle_command(text, frame, stop_event,
                                  detected_labels=latest_labels,
                                  use_detections=USE_DETECTIONS_IN_PROMPT)
        if response:
            speak(response)

stop_background_listener(wait_for_stop=False)
camera.release()
cv2.destroyAllWindows()
