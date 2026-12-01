import pyaudio
import numpy as np
from openwakeword.model import Model
import speech_recognition as sr


RATE = 16000
CHANNELS = 1
CHUNK = 1280


def wait_for_jarvis():

    model = Model(
        wakeword_models=["hey_jarvis"],
        inference_framework="onnx"
    )

    audio = pyaudio.PyAudio()

    stream = audio.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK
    )

    print("🎤 Listening for 'Hey Jarvis'...")

    try:
        while True:

            data = stream.read(
                CHUNK,
                exception_on_overflow=False
            )

            audio_frame = np.frombuffer(
                data,
                dtype=np.int16
            )

            prediction = model.predict(audio_frame)

            score = prediction.get("hey_jarvis", 0)

            if score > 0.5:
                print("\n🤖 Hey Jarvis detected!")
                return

    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()


def listen_for_commands(command_queue):
    """
    Listens in the background continuously and pushes every recognized
    phrase (lowercased) onto `command_queue`.

    This replaces the old single-purpose "stop" listener — instead of only
    checking for one phrase, it hands EVERY heard phrase to the main loop,
    which decides what to do with it (stop, a question, etc). This keeps
    the listening logic and the "what does this command mean" logic
    separate.

    Returns a `stop_listening` function — call it with
    stop_listening(wait_for_stop=False) to cancel the background listener.
    """

    recognizer = sr.Recognizer()
    mic = sr.Microphone()

    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)

    def callback(recognizer, audio):
        try:
            text = recognizer.recognize_google(audio).lower()
            print(f"🎧 Heard: {text}")
            command_queue.put(text)

        except sr.UnknownValueError:
            # Speech was unintelligible, ignore and keep listening
            pass
        except sr.RequestError as e:
            print(f"⚠️ Speech recognition error: {e}")

    stop_listening = recognizer.listen_in_background(mic, callback)
    return stop_listening