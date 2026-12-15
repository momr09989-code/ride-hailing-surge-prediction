"""Shared transformations for training and interactive predictions."""
import numpy as np


def time_features(frame):
    frame = frame.copy()
    for key, period in [("hour", 24), ("weekday", 7)]:
        angle = 2 * np.pi * frame.pop(key) / period
        frame[key + "_sin"] = np.sin(angle)
        frame[key + "_cos"] = np.cos(angle)
    return frame


def bounded_prediction(model, frame, floor):
    return np.maximum(floor, model.predict(frame))
