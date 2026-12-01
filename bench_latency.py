import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "app"))

from vision import ask_vision, reset_history
from config import GEMINI_MODEL


def percentile(values, p):
    """Return a percentile using the nearest-rank method."""
    values = sorted(values)

    if not values:
        return None

    index = max(0, min(len(values) - 1, int((p / 100) * len(values) + 0.999999) - 1))
    return values[index]


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Gemini vision response latency."
    )

    parser.add_argument("--image", required=True, help="Path to the test image")
    parser.add_argument(
        "--question",
        default="What do you see in this image?",
        help="Question sent to Gemini",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of API requests",
    )
    parser.add_argument(
        "--out",
        default="results/m1_latency.csv",
        help="CSV output path",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Seconds to wait between requests",
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")

    if args.delay < 0:
        parser.error("--delay cannot be negative")

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Validate the image before making API requests.
    with Image.open(image_path) as img:
        img.verify()

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    results = []

    print(f"Model: {GEMINI_MODEL}")
    print(f"Image: {image_path}")
    print(f"Trials: {args.trials}")
    print(f"Delay between requests: {args.delay} seconds")
    print("Running benchmark. Each trial makes a live Gemini API call.\n")

    for trial in range(1, args.trials + 1):
        if trial > 1 and args.delay > 0:
            time.sleep(args.delay)

        reset_history()

        start = time.perf_counter()
        error = ""
        answer = ""

        try:
            answer = ask_vision(str(image_path), args.question)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - start) * 1000
        success = not bool(error)

        results.append(
            {
                "trial": trial,
                "model": GEMINI_MODEL,
                "image": str(image_path),
                "question": args.question,
                "latency_ms": round(elapsed_ms, 2),
                "success": success,
                "error": error,
                "answer_chars": len(answer),
            }
        )

        status = "OK" if success else "FAILED"
        print(f"{trial:02d}/{args.trials}: {elapsed_ms:.0f} ms [{status}]")

        if error:
            # Keep the terminal output concise; full error remains in the CSV.
            print(f"    {error.splitlines()[0]}")

    # Write every trial, including failures, to the CSV.
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "trial",
                "model",
                "image",
                "question",
                "latency_ms",
                "success",
                "error",
                "answer_chars",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    successful = [
        row["latency_ms"]
        for row in results
        if row["success"]
    ]

    failed_count = len(results) - len(successful)

    print("\n=== GEMINI LATENCY RESULTS ===")
    print(f"Total trials: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {failed_count}")

    if successful:
        print(f"Mean:   {statistics.mean(successful):.2f} ms")
        print(f"Median: {statistics.median(successful):.2f} ms")
        print(f"P95:    {percentile(successful, 95):.2f} ms")
        print(f"Min:    {min(successful):.2f} ms")
        print(f"Max:    {max(successful):.2f} ms")
    else:
        print("No successful requests; latency statistics unavailable.")

    print(f"\nTrial data saved to: {output.resolve()}")
    print("Latency statistics exclude failed requests.")


if __name__ == "__main__":
    main()