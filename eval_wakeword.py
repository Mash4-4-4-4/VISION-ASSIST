"""Stage-by-stage latency benchmarks (repeatable, uses saved files).  Usage examples:
  python bench_latency.py detect --images datasets/samples/frames --reps 5                  # YOLO inference per frame
  python bench_latency.py detect --images datasets/samples/frames --reps 3 --reload-each    # reproduces the 'model loaded every frame' cost in app.py
  python bench_latency.py vision --queries datasets/samples/vision_queries.csv --network wired     # Gemini call, columns: image,question
  python bench_latency.py stt    --wavs datasets/samples/stt/audio                        # Google Web Speech recognition time
  python bench_latency.py tts    --reps 20                                      # time until speech starts
Every run appends rows to results/<stage>_<label>.csv and prints a JSON summary (median, p95, n)."""
import argparse, csv, glob, json, os, time
from common import summarize

def save(stage, label, rows):
    os.makedirs("results", exist_ok=True)
    path = f"results/{stage}_{label}.csv"
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("saved", path)

def imgs(folder):
    return sorted(sum([glob.glob(os.path.join(folder, e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))

def cmd_detect(a):
    import cv2
    from ultralytics import YOLO
    frames = [cv2.imread(p) for p in imgs(a.images)]
    assert frames, "no images found"
    model = YOLO(a.model)
    for _ in range(3): model(frames[0], verbose=False)          # warm-up (not recorded)
    rows = []
    for rep in range(a.reps):
        for i, fr in enumerate(frames):
            t = time.perf_counter()
            if a.reload_each: model = YOLO(a.model)             # what app.py currently does every loop iteration
            model(fr, imgsz=a.imgsz, verbose=False)
            rows.append({"rep": rep, "frame": i, "ms": (time.perf_counter() - t) * 1000})
    print(json.dumps(summarize([r["ms"] for r in rows])))
    save("detect", a.label + ("_reload" if a.reload_each else ""), rows)

def cmd_vision(a):
    from google import genai
    from PIL import Image
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rows, errors = [], 0
    with open(a.queries, newline="", encoding="utf8") as f:
        qs = list(csv.DictReader(f))
    for i, q in enumerate(qs * a.reps):
        t = time.perf_counter(); err = ""; text = ""
        try:
            text = client.models.generate_content(model=a.model, contents=[q["question"], Image.open(q["image"])]).text or ""
        except Exception as e:
            err = str(e)[:120]; errors += 1
        rows.append({"i": i, "network": a.network, "ms": (time.perf_counter() - t) * 1000, "chars": len(text), "error": err})
        time.sleep(a.sleep)
    ok = [r["ms"] for r in rows if not r["error"]]
    print(json.dumps({**summarize(ok), "failures": errors, "attempts": len(rows)}))
    save("vision", a.network, rows)

def cmd_stt(a):
    import speech_recognition as sr
    r = sr.Recognizer(); rows = []
    print("pause_threshold (silence that ends a phrase, added to every live query):", r.pause_threshold, "s")
    for p in sorted(glob.glob(os.path.join(a.wavs, "*.wav"))):
        with sr.AudioFile(p) as src: audio = r.record(src)
        t = time.perf_counter(); err = ""; text = ""
        try: text = r.recognize_google(audio)
        except Exception as e: err = type(e).__name__
        rows.append({"file": os.path.basename(p), "ms": (time.perf_counter() - t) * 1000, "text": text, "error": err})
    print(json.dumps(summarize([x["ms"] for x in rows if not x["error"]])))
    save("stt", a.label, rows)

def cmd_tts(a):
    import pyttsx3

    sentences = [
        "There is a chair on your left.",
        "I can see a bottle of water on the table in front of you.",
        "Sorry, I could not process that."
    ]

    rows = []

    for i in range(a.reps):
        eng = None
        start_token = None
        end_token = None
        marks = {}
        error = ""

        try:
            eng = pyttsx3.init("sapi5")
            eng.setProperty("rate", 150)

            def on_start(name):
                if name == f"trial_{i}":
                    marks["started"] = time.perf_counter()

            def on_end(name, completed):
                if name == f"trial_{i}":
                    marks["finished"] = time.perf_counter()
                    marks["completed"] = bool(completed)

            start_token = eng.connect("started-utterance", on_start)
            end_token = eng.connect("finished-utterance", on_end)

            t0 = time.perf_counter()
            eng.say(sentences[i % len(sentences)], f"trial_{i}")
            eng.runAndWait()
            t1 = time.perf_counter()

        except Exception as exc:
            t1 = time.perf_counter()
            error = repr(exc)
            if "t0" not in locals():
                t0 = t1

        finally:
            if eng is not None:
                try:
                    if start_token is not None:
                        eng.disconnect(start_token)
                    if end_token is not None:
                        eng.disconnect(end_token)
                    eng.stop()
                except Exception as exc:
                    if not error:
                        error = repr(exc)

        rows.append({
            "i": i,
            "text": sentences[i % len(sentences)],
            "ms_to_start_callback": (
                (marks["started"] - t0) * 1000
                if "started" in marks else None
            ),
            "ms_to_finish_callback": (
                (marks["finished"] - t0) * 1000
                if "finished" in marks else None
            ),
            "ms_total": (t1 - t0) * 1000,
            "completed": marks.get("completed", False),
            "error": error
        })

    valid = [
        r["ms_total"] for r in rows
        if r["completed"] and not r["error"]
    ]

    print(json.dumps({
        "trials": len(rows),
        "successful": len(valid),
        "failed": len(rows) - len(valid),
        "total_time_ms": summarize(valid) if valid else None,
        "note": "Callback latency is not audible-onset latency."
    }))

    save("tts", a.label, rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect"); d.add_argument("--images", required=True); d.add_argument("--model", default="yolov8n.pt")
    d.add_argument("--reps", type=int, default=5); d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--reload-each", action="store_true"); d.add_argument("--label", default="laptop"); d.set_defaults(f=cmd_detect)
    v = sub.add_parser("vision"); v.add_argument("--queries", required=True); v.add_argument("--model", default="gemini-3.5-flash-lite")
    v.add_argument("--network", default="wired"); v.add_argument("--reps", type=int, default=1); v.add_argument("--sleep", type=float, default=1.0); v.set_defaults(f=cmd_vision)
    s = sub.add_parser("stt"); s.add_argument("--wavs", required=True); s.add_argument("--label", default="wired"); s.set_defaults(f=cmd_stt)
    t = sub.add_parser("tts"); t.add_argument("--reps", type=int, default=20); t.add_argument("--label", default="pyttsx3"); t.set_defaults(f=cmd_tts)
    a = ap.parse_args(); a.f(a)
