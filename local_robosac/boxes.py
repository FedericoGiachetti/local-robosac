"""Predictions as arrays of metric box corners, and the original post-processing and matcher of ROBOSAC.

A prediction is a pair ``(boxes, scores)``: ``boxes`` has shape (n, 4, 2) with the corners of each box in the ego
frame M (metric x, y) and ``scores`` has shape (n,). Both are the output of the detector's own post-processing
(score threshold 0.7, then greedy polygon NMS with IoU 0.01).
"""
import contextlib
import importlib.util
import io
from functools import lru_cache

import numpy as np

from . import DETECTOR_ROOT


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def original_nms():
    """The NMS of the detector (``score > 0.7`` filter, then greedy polygon NMS), loaded from its source file."""
    path = DETECTOR_ROOT / "coperception" / "utils" / "postprocess.py"
    return _load(path, "robosac_original_postprocess").non_max_suppression


@lru_cache(maxsize=1)
def original_matcher():
    """``associate_2_detections`` of ROBOSAC: Hungarian matching of two box sets at IoU 0.5, returns the match count."""
    path = DETECTOR_ROOT / "tools" / "det" / "box_matching.py"
    return _load(path, "robosac_original_matching").associate_2_detections


def prediction_arrays(prediction):
    """Validate one prediction (finite numeric boxes and scores of equal length); empty predictions are allowed."""
    boxes, scores = prediction
    boxes = np.asarray(boxes).reshape(-1, 4, 2)
    scores = np.asarray(scores).reshape(-1)
    if boxes.dtype.kind not in "fiu" or not np.isfinite(boxes).all():
        raise ValueError("expected finite numeric box corners")
    if len(boxes) != len(scores) or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
        raise ValueError("box/score mismatch or nonfinite scores")
    return boxes, scores


def float_prediction(prediction):
    """float32 arrays of a prediction (the stored precision)."""
    b, s = prediction
    return np.asarray(b, np.float32).reshape(-1, 4, 2), np.asarray(s, np.float32).reshape(-1)


def nms_predictions(prediction):
    """Apply the detector's NMS once more, keeping the relative order of the retained boxes.

    Used after boxes of different predictions have been put together; on a prediction that already went through
    the NMS it changes nothing.
    """
    boxes, scores = prediction_arrays(prediction)
    if not len(boxes):
        return boxes.copy(), scores.copy()
    with contextlib.redirect_stdout(io.StringIO()):
        kept = sorted(original_nms()(boxes, scores, threshold=.01))
    return boxes[kept].copy(), scores[kept].copy()
