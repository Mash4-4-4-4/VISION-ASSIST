import time
import pyttsx3


def speak(text):
    """Speak text and measure TTS engine start-event latency."""
    print(f"Jarvis: {text}")

    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.setProperty("volume", 1.0)

    start_time = time.perf_counter()
    start_event = {"ms_to_start": None}

    def on_started(name):
        if start_event["ms_to_start"] is None:
            start_event["ms_to_start"] = (
                time.perf_counter() - start_time
            ) * 1000

    engine.connect("started-utterance", on_started)

    try:
        engine.say(text)
        engine.runAndWait()
    finally:
        engine.stop()

    result = start_event["ms_to_start"]

    if result is None:
        print("TTS start latency: NOT MEASURED")
    else:
        print(f"TTS start latency: {result:.2f} ms")

    return result