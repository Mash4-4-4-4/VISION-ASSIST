
"""
Shared evaluation utilities for VisionAssist.

Includes:
- Bounding-box matching using Intersection over Union (IoU)
- Precision, recall, and F-beta calculation
"""


def calculate_iou(box_a, box_b):
    """
    Calculate IoU between two bounding boxes.

    Each box uses normalized or absolute coordinates:
    (x_min, y_min, x_max, y_max).
    Both boxes must use the same coordinate system.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)
    intersection = intersection_width * intersection_height

    area_a = (
        max(0.0, box_a[2] - box_a[0])
        * max(0.0, box_a[3] - box_a[1])
    )
    area_b = (
        max(0.0, box_b[2] - box_b[0])
        * max(0.0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def match_detections(predictions, ground_truth, iou_threshold=0.5):
    """
    Match predictions to ground-truth boxes.

    Args:
        predictions: List of (confidence, bounding_box) tuples.
        ground_truth: List of ground-truth bounding boxes.
        iou_threshold: Minimum IoU for a correct match.

    Returns:
        (true_positives, false_positives, false_negatives)
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")

    # Process highest-confidence predictions first.
    predictions = sorted(
        predictions,
        key=lambda item: item[0],
        reverse=True
    )

    matched_ground_truth = set()
    true_positives = 0
    false_positives = 0

    for confidence, predicted_box in predictions:
        best_iou = 0.0
        best_index = None

        for index, actual_box in enumerate(ground_truth):
            if index in matched_ground_truth:
                continue

            score = calculate_iou(predicted_box, actual_box)

            if score > best_iou:
                best_iou = score
                best_index = index

        if best_index is not None and best_iou >= iou_threshold:
            true_positives += 1
            matched_ground_truth.add(best_index)
        else:
            false_positives += 1

    false_negatives = len(ground_truth) - len(matched_ground_truth)

    return true_positives, false_positives, false_negatives


def prf(tp, fp, fn, beta=2.0):
    """
    Calculate precision, recall, and F-beta.

    beta > 1 gives more weight to recall.
    beta < 1 gives more weight to precision.

    Returns:
        (precision, recall, f_beta)
    """
    if beta <= 0:
        raise ValueError("beta must be greater than zero")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    beta_squared = beta ** 2
    denominator = beta_squared * precision + recall

    f_beta = (
        (1 + beta_squared) * precision * recall / denominator
        if denominator
        else 0.0
    )

    return precision, recall, f_beta
