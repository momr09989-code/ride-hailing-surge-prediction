"""Local surge prediction GUI using the fitted model and its training schema."""
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import joblib
import pandas as pd


def build_window(bundle):
    root = tk.Tk()
    cfg = bundle["config"]
    root.title(f'{cfg["company_value"]} surge prediction')
    panel = ttk.Frame(root, padding=16)
    panel.grid()
    fields = {}
    labels = {"distance": "Distance (miles)", "temp": "Temperature (°F)", "wind": "Wind (mph)",
              "pressure": "Pressure (hPa)", "humidity": "Humidity (0–1)", "clouds": "Cloud cover (0–1)",
              "name": "Service", "hour": "Local hour", "weekday": "Weekday (Monday = 0)"}
    options = {**bundle["choices"], "hour": list(range(24)), "weekday": list(range(7))}
    for row, field in enumerate([*bundle["defaults"], *options]):
        ttk.Label(panel, text=labels.get(field, field.title())).grid(row=row, column=0, sticky="w")
        if field in options:
            widget = ttk.Combobox(panel, values=options[field], state="readonly")
            widget.current(1 if field == "destination" and len(options[field]) > 1 else 0)
        else:
            widget = ttk.Entry(panel)
            widget.insert(0, str(round(bundle["defaults"][field], 3)))
        widget.grid(row=row, column=1, pady=2)
        fields[field] = widget
    result = tk.StringVar()

    def predict():
        try:
            row = {key: field.get() for key, field in fields.items()}
            if "source" in row and row["source"] == row.get("destination"):
                result.set("Choose different pickup and destination areas.")
                return
            for key in [*bundle["defaults"], "hour", "weekday"]:
                row[key] = float(row[key])
                if not math.isfinite(row[key]) or (key in cfg.get("nonnegative_features", []) and row[key] < 0):
                    raise ValueError(key)
            for key in ("humidity", "clouds"):
                if key in row and not 0 <= row[key] <= 1:
                    result.set(f"{key.title()} must be between 0 and 1.")
                    return
            value = bundle["pipeline"].predict(pd.DataFrame([row]))[0]
            result.set(f"Estimated multiplier   {value:.3f}×")
        except ValueError:
            result.set("Check the numeric inputs and distance.")
    button = ttk.Button(panel, text="Predict surge", command=predict)
    button.grid(row=len(fields), columnspan=2, pady=8)
    ttk.Label(panel, textvariable=result).grid(row=len(fields)+1, columnspan=2)
    return root, button, result


if __name__ == "__main__":
    artifact = Path(__file__).resolve().parents[1] / "reports/model.joblib"
    window, _, _ = build_window(joblib.load(artifact))
    window.mainloop()


