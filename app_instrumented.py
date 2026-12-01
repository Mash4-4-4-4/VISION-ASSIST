"""False-rejection rate (positives) and false accepts per hour (negatives) for openWakeWord 'hey_jarvis',
swept over thresholds. Your app uses threshold 0.5.
  python eval_wakeword.py --pos data/wake/pos --neg data/wake/neg"""
import argparse, glob, os, wave
import numpy as np
from common import count_events, wilson_interval
CHUNK, RATE = 1280, 16000
def read_wav(p):
    with wave.open(p) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, f"{p}: need 16 kHz mono 16-bit"
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
def scores(model, audio):
    if hasattr(model, "reset"): model.reset()
    out = []
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        pred = model.predict(audio[i:i + CHUNK]); out.append(pred.get("hey_jarvis", next(iter(pred.values()))))
    return out
ap = argparse.ArgumentParser(); ap.add_argument("--pos", required=True); ap.add_argument("--neg", required=True)
ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); a = ap.parse_args()
from openwakeword.model import Model
model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
pos = [max(scores(model, read_wav(p)) or [0]) for p in sorted(glob.glob(os.path.join(a.pos, "*.wav")))]
neg_hours, neg_scores = 0.0, []
for p in sorted(glob.glob(os.path.join(a.neg, "*.wav"))):
    audio = read_wav(p); neg_hours += len(audio) / RATE / 3600; neg_scores.append(scores(model, audio))
refractory = int(2.0 * RATE / CHUNK)          # one real trigger = at most one count per 2 s
print(f"{len(pos)} positive clips, {neg_hours:.2f} h of negative audio")
print(f"{'thr':>5s}{'FRR':>8s}{'95% CI':>18s}{'false accepts / h':>20s}")
for t in a.thresholds:
    missed = sum(s < t for s in pos); lo, hi = wilson_interval(missed, len(pos))
    fa = sum(count_events(s, t, refractory) for s in neg_scores) / max(neg_hours, 1e-9)
    print(f"{t:5.2f}{missed/max(len(pos),1):8.3f}   [{lo:.3f}, {hi:.3f}]{fa:20.2f}" + ("   <- current app setting" if abs(t - 0.5) < 1e-9 else ""))
