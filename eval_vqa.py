"""Shared helpers: statistics, error rates, VizWiz-style scoring, wake-word event counting.
Pure Python (no third-party packages) so it can be unit-tested anywhere."""
import math, re, string, statistics

def pct(values, p):
    """Linear-interpolated percentile (p in 0..100)."""
    v = sorted(values)
    if not v: return float('nan')
    k = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (k - lo)

def summarize(values):
    """Median, p95, mean, min, max, n  (values in the same unit, e.g. ms)."""
    if not values: return {"n": 0}
    return {"n": len(values), "median": round(statistics.median(values), 1), "p95": round(pct(values, 95), 1),
            "mean": round(statistics.fmean(values), 1), "min": round(min(values), 1), "max": round(max(values), 1)}

def levenshtein(a, b):
    """Edit distance between two sequences (strings for CER, word lists for WER)."""
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def norm_text(s):
    return re.sub(r"\s+", " ", s.strip())

def cer(ref, hyp):
    ref, hyp = norm_text(ref), norm_text(hyp)
    return levenshtein(ref, hyp) / max(1, len(ref))

def wer(ref, hyp):
    r, h = norm_text(ref).lower().split(), norm_text(hyp).lower().split()
    return levenshtein(r, h) / max(1, len(r))

_ART = {"a", "an", "the"}
def norm_answer(s):
    """Simple VizWiz/VQA-style normalisation (lowercase, strip punctuation and articles).
    NOTE: approximation of the official evaluation code; use the official script for final numbers."""
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in s.split() if w not in _ART)

def vqa_accuracy(pred, human_answers):
    """min(1, #humans who gave this answer / 3)  -- the standard VQA accuracy rule."""
    p = norm_answer(pred)
    matches = sum(1 for a in human_answers if norm_answer(a) == p)
    return min(1.0, matches / 3.0)

ABSTAIN_PATTERNS = ["can't tell", "cannot tell", "can not tell", "unable to", "not clear", "unclear", "can't see",
                    "cannot see", "not visible", "too blurry", "blurry", "unanswerable", "not possible to determine",
                    "i can't", "i cannot", "difficult to", "doesn't show", "does not show", "no way to"]
def looks_like_abstention(text):
    t = text.lower()
    return any(p in t for p in ABSTAIN_PATTERNS)

def count_events(scores, threshold, refractory_chunks):
    """Count distinct wake-word activations in a stream of per-chunk scores.
    After an activation, ignore the next `refractory_chunks` chunks (matches one real trigger)."""
    n, i = 0, 0
    while i < len(scores):
        if scores[i] >= threshold:
            n += 1; i += refractory_chunks
        else:
            i += 1
    return n

def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0: return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

# ---------- detection matching (implements the TP / FP / FN definitions of Equation 1) ----------
def iou_xyxy(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def match_detections(preds, gts, iou_thr=0.5):
    """preds: list of (conf, box); gts: list of box (same class, same image).
    Greedy matching by descending confidence. Returns (TP, FP, FN)."""
    used = [False] * len(gts); tp = fp = 0
    for conf, pb in sorted(preds, key=lambda x: -x[0]):
        best, bj = 0.0, -1
        for j, gb in enumerate(gts):
            if used[j]: continue
            v = iou_xyxy(pb, gb)
            if v > best: best, bj = v, j
        if best >= iou_thr: used[bj] = True; tp += 1
        else: fp += 1
    return tp, fp, len(gts) - sum(used)

def prf(tp, fp, fn, beta=2.0):
    p = tp / (tp + fp) if tp + fp else float('nan')
    r = tp / (tp + fn) if tp + fn else float('nan')
    f = (1 + beta**2) * p * r / (beta**2 * p + r) if (p == p and r == r and (beta**2 * p + r) > 0) else float('nan')
    return p, r, f
