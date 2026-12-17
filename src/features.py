"""Shared transformations for training and interactive predictions."""
import math
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def time_features(frame):
    frame = frame.copy()
    if "source" in frame:
        # A six-hour block keeps the source/time interaction low-dimensional.
        frame["source_period"] = (frame.source.fillna("Unknown").astype(str) + "|" +
                                  (frame.hour.astype(int) // 6).astype(str))
    for key, period in [("hour", 24), ("weekday", 7)]:
        angle = 2 * np.pi * frame.pop(key) / period
        frame[key + "_sin"] = np.sin(angle)
        frame[key + "_cos"] = np.cos(angle)
    return frame


def bounded_prediction(model, frame, floor):
    return np.maximum(floor, model.predict(frame))


def estimate(bundle, row, options):
    cfg = bundle["config"]
    values = {}
    for key in bundle["defaults"]:
        try:
            values[key] = float(row[key])
        except (ValueError, TypeError, OverflowError):
            raise ValueError(key) from None
    for key, choices in options.items():
        if row[key] not in choices:
            raise ValueError(key)
        values[key] = row[key]
    if "source" in values and values["source"] == values.get("destination"):
        raise ValueError("route")
    for key in bundle["defaults"]:
        v = values[key]
        if (not math.isfinite(v) or (key in [*cfg.get("nonnegative_features", []), "wind"] and v < 0)
                or (key in ("humidity", "clouds") and not 0 <= v <= 1)
                or (key in ("pressure", "distance") and v <= 0)):
            raise ValueError(key)
    frame = pd.DataFrame([values])
    if bundle.get("cyclic"):
        frame = time_features(frame)
    with threadpool_limits(limits=1):
        value = float(bounded_prediction(bundle["pipeline"], frame, cfg["normal_multiplier"])[0])
    if not math.isfinite(value):
        raise ValueError("range")
    return value


def range_warnings(bundle, row):
    return [k for k, (low, high) in bundle.get("ranges", {}).items()
            if not low <= float(row[k]) <= high]


def nearest(bundle, value):
    levels = bundle.get("levels", [])
    return min(levels, key=lambda x: abs(value-x)) if levels else None
