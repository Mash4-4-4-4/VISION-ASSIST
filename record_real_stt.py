
import csv
import time
from pathlib import Path

import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
CHANNELS = 1
MIC_DEVICE = 1
DURATION_SECONDS = 6

OUTPUT_DIR = Path("data/stt/real_voice")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENTENCES = [
    "Hey Jarvis, what is in front of me?",
    "Describe the room around me.",
    "Is there a chair nearby?",
    "Read the text on this label.",
    "Where is the nearest door?",
    "Is anyone standing in front of me?",
    "What objects are on the table?",
    "Please describe this scene.",
    "Stop listening, Jarvis.",
    "Can you read that sign aloud?",
]

transcript_path = OUTPUT_DIR / "transcripts.csv"

print("Real-voice STT recording")
print("Use your normal speaking voice.")
print("Keep the microphone at a consistent distance.")
print("Each clip has a 6-second recording window.")

rows = []

for i, sentence in enumerate(SENTENCES, start=1):
    filename = f"real_{i:02d}.wav"
    filepath = OUTPUT_DIR / filename

    print(f"\nClip {i}/{len(SENTENCES)}")
    print(f"Say exactly: {sentence}")
    input("Press Enter when you are ready to record...")

    print("Recording in 2 seconds...")
    time.sleep(2)
    print("RECORDING NOW. Speak once.")

    audio = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=MIC_DEVICE,
    )
    sd.wait()

    sf.write(filepath, audio, SAMPLE_RATE, subtype="PCM_16")
    rows.append({
        "filename": filename,
        "reference": sentence,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
    })

    print(f"Saved: {filepath}")

with transcript_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "reference", "sample_rate", "channels"],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nCompleted: {len(rows)} recordings")
print(f"Transcripts saved to: {transcript_path}")

