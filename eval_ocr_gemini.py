import sys
import csv
import json
import time
import re
import string
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "app"))

from config import GEMINI_API_KEY, GEMINI_MODEL
from google import genai
from PIL import Image

DATA_DIR = ROOT / "datasets" / "samples" / "ocr"
IMAGE_DIR = DATA_DIR / "images"
REFERENCE_FILE = DATA_DIR / "references.csv"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

client = genai.Client(api_key=GEMINI_API_KEY)


def normalise(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    return previous[-1]


def word_error_count(reference, prediction):
    a = normalise(reference).split()
    b = normalise(prediction).split()
    return edit_distance(a, b), len(a)


def main():
    with REFERENCE_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        references = list(csv.DictReader(f))

    if not references:
        raise SystemExit("No reference rows found in references.csv")

    rows = []
    for index, item in enumerate(references, 1):
        filename = item["image"].strip()
        reference = item["reference_text"].strip()
        image_path = IMAGE_DIR / filename

        row = {
            "image": filename,
            "reference_text": reference,
            "prediction": "",
            "latency_ms": "",
            "cer_errors": "",
            "reference_chars": len(normalise(reference)),
            "wer_errors": "",
            "reference_words": len(normalise(reference).split()),
            "exact_match": "",
            "error": ""
        }

        if not image_path.is_file():
            row["error"] = "Image file not found"
            rows.append(row)
            print(f"[{index}/{len(references)}] MISSING: {filename}")
            continue

        try:
            prompt = (
                "Transcribe all visible text in this image exactly. "
                "Preserve the original words, numbers, and punctuation. "
                "Do not describe the image or add explanations. "
                "Return only the transcribed text."
            )

            start = time.perf_counter()
            with Image.open(image_path) as im:
                image = im.convert("RGB")
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[prompt, image]
                )
            elapsed = (time.perf_counter() - start) * 1000

            prediction = (response.text or "").strip()
            if not prediction:
                candidates = getattr(response, "candidates", None)
                feedback = getattr(response, "prompt_feedback", None)
                print("EMPTY RESPONSE METADATA:", {
                    "candidates": str(candidates)[:1200],
                    "prompt_feedback": str(feedback)[:500]
                })
                raise ValueError("Model returned an empty transcription; inspect metadata above")

            ref_norm = normalise(reference)
            pred_norm = normalise(prediction)
            c_errors = edit_distance(ref_norm, pred_norm)
            w_errors, _ = word_error_count(reference, prediction)

            row.update({
                "prediction": prediction,
                "latency_ms": round(elapsed, 2),
                "cer_errors": c_errors,
                "wer_errors": w_errors,
                "exact_match": int(ref_norm == pred_norm)
            })

            print(
                f"[{index}/{len(references)}] {filename}: "
                f"{elapsed:.0f} ms, exact={row['exact_match']}"
            )

        except Exception as exc:
            row["error"] = str(exc)[:500]
            print(f"[{index}/{len(references)}] ERROR: {filename}: {exc}")

        rows.append(row)
        time.sleep(5)

    output_csv = RESULT_DIR / "ocr_gemini.csv"
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    valid = [r for r in rows if not r["error"] and r["prediction"]]
    total_char_errors = sum(int(r["cer_errors"]) for r in valid)
    total_chars = sum(int(r["reference_chars"]) for r in valid)
    total_word_errors = sum(int(r["wer_errors"]) for r in valid)
    total_words = sum(int(r["reference_words"]) for r in valid)
    exact = sum(int(r["exact_match"]) for r in valid)
    latencies = [float(r["latency_ms"]) for r in valid]

    summary = {
        "model": GEMINI_MODEL,
        "images_in_reference_file": len(references),
        "successful_images": len(valid),
        "failed_images": len(references) - len(valid),
        "cer": total_char_errors / total_chars if total_chars else None,
        "wer": total_word_errors / total_words if total_words else None,
        "exact_match_accuracy": exact / len(valid) if valid else None,
        "mean_latency_ms": mean(latencies) if latencies else None,
        "median_latency_ms": median(latencies) if latencies else None,
        "min_latency_ms": min(latencies) if latencies else None,
        "max_latency_ms": max(latencies) if latencies else None,
        "note": (
            "Synthetic-image baseline only. CER/WER use lowercased text "
            "with whitespace normalised; punctuation is retained."
        )
    }

    output_json = RESULT_DIR / "ocr_gemini_summary.json"
    output_json.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nOCR SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved per-image results: {output_csv}")
    print(f"Saved summary: {output_json}")


if __name__ == "__main__":
    main()
