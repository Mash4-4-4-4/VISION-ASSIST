# VisionAssist measurement kit

Goal: produce REAL numbers for the chapter from YOUR code. Nothing here invents data.
Scripts are syntax-checked and the metric functions are unit-tested (`python test_common.py`), but they have not been run against
your microphone, camera, API key or models. Expect to fix small path or version problems on first run.

## 0. Security first (do this today)
* `backend/app/.env` and `.code/settings.json.local` in your zip contain API keys in plain text. Revoke/rotate BOTH keys now,
  delete `.code/settings.json.local`, add `.env` to `.gitignore`, and never upload them to a repo, chat or the chapter's code link.
* Use an environment variable for the key when running these scripts:  `set GEMINI_API_KEY=...` (Windows) / `export GEMINI_API_KEY=...`.

## 1. Fix the code BEFORE measuring (otherwise you measure bugs)
Commit the fixed version and write the commit hash in the chapter (reproducibility).

A. `app.py`: the detector is rebuilt every frame and its output is thrown away. Move it out of the loop and check `success` first:
```python
detector = ObjectDetector()            # once, before the loop
while True:
    success, frame = camera.read()
    if not success: break
    annotated, results = detector.detect(frame)
```
   Then DECIDE: (a) use the detections (announce hazards / pass labels to Gemini) or (b) leave YOLO out of the chapter's claims.
B. `commands.py`: `if "stop" in text` ends the program for ANY sentence containing "stop" ("is that a stop sign?").
   Use `STOP_PHRASES = {"stop", "stop jarvis", "goodbye"}` and `if text in STOP_PHRASES:`.
C. `vision.py`: every question is sent alone, so there is NO multi-turn memory today. Either say so in the chapter, or add bounded history:
```python
HISTORY, K = [], 4                       # text-only (question, answer) pairs, last K turns
def ask_vision(image_path, question):
    ctx = "".join(f"Q: {q}\nA: {a}\n" for q, a in HISTORY[-K:])
    prompt = f"{ctx}Q: {question}\nA:" if ctx else question
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=[prompt, Image.open(image_path)])
    HISTORY.append((question, resp.text)); return resp.text
```
D. Know what leaves the device today: after "Hey Jarvis", EVERY phrase is sent to Google speech recognition and then (with a camera frame)
   to Gemini. The chapter's privacy text must say this.

## 2. Setup
`pip install -r requirements.txt`  then put your files in `data/` as shown below. All outputs go to `results/*.csv`.

## 3. The measurements (about 4 days of part-time work)
| # | What | Exactly what to do | Minimum size | Command |
|---|------|--------------------|--------------|---------|
| M1 | End-to-end latency (live) | Copy `instrumented/app_instrumented.py` into `backend/app/`, run it, say "Hey Jarvis", ask 30+ varied questions (same list every run). Do it on wired/Wi-Fi AND on a phone hotspot. Run once with `--with-detector`, once without | 50 answered queries per condition | `python app_instrumented.py` then `python summarize_e2e.py latency_log.jsonl` |
| M2 | Stage latency (repeatable) | Save 20 frames to `datasets/samples/frames/`; make `datasets/samples/vision_queries.csv` (columns `image,question`); record 20 WAVs of questions in `datasets/samples/stt/audio/` | 100 calls per stage | `python bench_latency.py detect --images datasets/samples/frames --reps 5` and again with `--reload-each` (shows the cost of the current bug); `... vision --queries datasets/samples/vision_queries.csv --network wired`; `... stt --wavs datasets/samples/stt/audio`; `... tts --reps 20` |
| M3 | Detection precision/recall | Photograph 200 frames in the places users would be (varied light). Annotate EVERY instance of 5-8 COCO classes (suggest 0 person, 56 chair, 57 couch, 58 potted plant, 60 dining table, 13 bench) in YOLO format (Roboflow/CVAT/LabelImg). Put images in `datasets/samples/det/images`, labels in `datasets/samples/det/labels` | 200 images, 300+ boxes | `python eval_detection.py --root datasets/samples/det --classes 0 56 57 58 60 13 --conf 0.25` |
| M4 | Text reading (OCR) | Photograph 60 labels/signs/medicine boxes: 15 each flat, curved, dim, glare. Name files `flat_01.jpg`; type the exact printed text into `flat_01.txt` | 60 images | `python eval_ocr.py --folder datasets/samples/ocr --engines tesseract easyocr gemini` |
| M5 | Wake word | `python record_clips.py pos --n 60 --out data/wake/pos` (vary speaker/distance/noise), `python record_clips.py neg --minutes 60 --out data/wake/neg` (talk, TV, kitchen; never say the wake word) | 60 positives, 1 h negatives (more is better) | `python eval_wakeword.py --pos data/wake/pos --neg data/wake/neg` |
| M6 | Visual QA on blind-user images | Download VizWiz-VQA validation set; run on a random sample (seed fixed) | 100 questions | `python eval_vqa.py --val-json ... --images ... --n 100` |

NOT measurable yet (do not report numbers for them): long-term memory, local speech-to-text, local VLM, depth estimation, hazard monitoring,
and "multi-turn" unless you apply fix C. 'step' and 'door' are NOT COCO classes: without fine-tuning (`yolo train data=your.yaml model=yolov8n.pt epochs=50`
on a labelled set split by SCENE, not by frame) you cannot report hazard-class results for them.

## 4. Where each number goes in the chapter
| Chapter location | Fill with |
|---|---|
| Table 3 (replace targets) | M1/M2: median and p95 for silence_wait, stt, queue_wait, gemini, tts_start, total; cloud (wired vs hotspot) |
| Figure 2 | stacked bars of the MEASURED medians |
| Section 4.1 + Table 6 | M3 counts TP/FP/FN, precision, recall, F2 per class, conf and IoU settings, n images |
| Text reading | M4 CER/WER per engine and condition |
| Wake word | M5 FRR with 95% CI, false accepts/hour per threshold |
| Visual QA | M6 accuracy, abstention on answerable vs unanswerable, latency |
| Reproducibility table | OS, CPU/GPU, Python and package versions (`pip freeze`), Gemini model id + thinking level, git commit, seeds |

## 5. Rules for honest reporting
Report n for every number; keep the raw CSVs; report failures and API errors; say who the speakers/photographers were; if a result is poor, publish it
(poor but honest beats good but unverifiable). Small samples: use the confidence intervals printed by the scripts and say the sample is small.
