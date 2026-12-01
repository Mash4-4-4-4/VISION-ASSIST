
"""Shared evaluation utilities for VisionAssist."""

import math
import re
import string
import statistics


def pct(values, p):
    values = sorted(values)
    if not values:
        return float("nan")
    k = (len(values) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] if lo == hi else values[lo] + (
        values[hi] - values[lo]
    ) * (k - lo)


def summarize(values):
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": round(statistics.median(values), 1),
        "p95": round(pct(values, 95), 1),
        "mean": round(statistics.fmean(values), 1),
        "min": round(min(values), 1),
        "max": round(max(values), 1),
    }


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def norm_text(s):
    return re.sub(r"\s+", " ", s.strip())


def cer(ref, hyp):
    ref, hyp = norm_text(ref), norm_text(hyp)
    return levenshtein(ref, hyp) / max(1, len(ref))


def wer(ref, hyp):
    ref = norm_text(ref).lower().split()
    hyp = norm_text(hyp).lower().split()
    return levenshtein(ref, hyp) / max(1, len(ref))


_ARTICLES = {"a", "an", "the"}


def norm_answer(s):
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(
        word for word in s.split() if word not in _ARTICLES
    )


def vqa_accuracy(pred, human_answers):
    answer = norm_answer(pred)
    matches = sum(
        norm_answer(a) == answer for a in human_answers
    )
    return min(1.0, matches / 3.0)


ABSTAIN_PATTERNS = [
    "can't tell", "cannot tell", "can not tell", "unable to",
    "not clear", "unclear", "can't see", "cannot see",
    "not visible", "too blurry", "blurry", "unanswerable",
    "not possible to determine", "i can't", "i cannot",
    "difficult to", "doesn't show", "does not show",
    "no way to",
]


def looks_like_abstention(text):
    text = text.lower()
    return any(p in text for p in ABSTAIN_PATTERNS)


def count_events(scores, threshold, refractory_chunks):
    count, i = 0, 0
    while i < len(scores):
        if scores[i] >= threshold:
            count += 1
            i += refractory_chunks
        else:
            i += 1
    return count


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(
        p * (1 - p) / n + z * z / (4 * n * n)
    ) / d
    return center - half, center + half


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(preds, gts, iou_thr=0.5):
    used = [False] * len(gts)
    tp = fp = 0
    for conf, pred_box in sorted(preds, key=lambda x: -x[0]):
        best_iou, best_idx = 0.0, -1
        for j, gt_box in enumerate(gts):
            if used[j]:
                continue
            score = iou_xyxy(pred_box, gt_box)
            if score > best_iou:
                best_iou, best_idx = score, j
        if best_iou >= iou_thr:
            used[best_idx] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, len(gts) - sum(used)


def prf(tp, fp, fn, beta=2.0):
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    denominator = beta**2 * precision + recall
    fbeta = (
        (1 + beta**2) * precision * recall / denominator
        if precision == precision
        and recall == recall
        and denominator > 0
        else float("nan")
    )
    return precision, recall, fbeta


# Backward-compatible name from the earlier common.py.
def calculate_iou(box_a, box_b):
    return iou_xyxy(box_a, box_b)
