"""Check the Boston submission against the raw CSVs and the local fitted model."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.dataset import ROOT, load_quotes, partitions, invalid_mask
from src.features import bounded_prediction, time_features


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


class SubmissionTests(unittest.TestCase):
    def test_selection(self):
        report = read("reports/evaluation.json")
        for candidate in report["candidates"]:
            self.assertEqual(len(candidate["fold_rmse"]), 3)
            self.assertAlmostEqual(np.mean(candidate["fold_rmse"]), candidate["cv_rmse"])
        best = min(report["candidates"], key=lambda row: row["cv_rmse"])
        for key in ("model", "settings", "cv_rmse"):
            self.assertEqual(report[key], best[key])
        rows = {row["model"]: row for row in report["comparison"]}
        self.assertEqual(set(rows), {row["model"] for row in report["candidates"]})
        self.assertIn("Weighted boosting", rows)
        for name in ("Polynomial regression", "SGD regression", "Bagging", "RBF SVR"):
            row = rows[name]
            limit = 8000 if name == "RBF SVR" else report["train_rows"]
            self.assertEqual(row["fit_rows"], min(limit, report["train_rows"]))
            self.assertEqual(row["fold_fit_rows"], [
                min(limit, fold["train"]["rows"]) for fold in report["folds"]
            ])

    def test_boston_pipeline(self):
        cfg = read("config/dataset.json")
        if not all((ROOT / path).exists() for path in (cfg["path"], cfg["weather"]["path"])):
            self.skipTest("Requires the original Boston CSV files")
        report = read("reports/evaluation.json")
        self.assertEqual(cfg, report["configuration"])
        data, numeric, quality = load_quotes(cfg)
        self.assertEqual(data.attrs["cleaning"], report["cleaning"])
        self.assertEqual(quality, report["weather_quality"])
        keys = [cfg["timestamp_column"], cfg["target_column"],
                *cfg["numeric_features"], *cfg["categorical_features"]]
        self.assertFalse(data.duplicated(keys).any())
        times = data[cfg["timestamp_column"]].dt.tz_convert(cfg["timezone"])
        train, test, _ = partitions(times, cfg)
        flags = pd.Series(False, index=data.index)
        for name in numeric:
            values = data[name]
            self.assertFalse(invalid_mask(values, name, cfg).any())
            q1, q3 = values[train].quantile([.25, .75])
            margin = 1.5 * (q3 - q1)
            flags |= values.lt(q1 - margin) | values.gt(q3 + margin)
        counts = read("reports/outlier_counts.json")
        self.assertEqual(flags.sum(), counts["unique_flags"])
        self.assertEqual(flags[train].sum(), counts["train_flags"])
        self.assertEqual(flags[test].sum(), counts["test_flags"])
        y = data[cfg["target_column"]]
        self.assertEqual({str(k): v for k, v in y.value_counts().items()},
                         read("reports/summary.json")["distribution"])
        x = time_features(data[numeric + cfg["categorical_features"]].assign(
            hour=times.dt.hour, weekday=times.dt.weekday))
        bundle = joblib.load(ROOT / "reports/model.joblib")
        self.assertEqual(bundle["config"], cfg)
        model = bundle["pipeline"]
        for key, value in report["settings"].items():
            self.assertEqual(model.get_params()[key], value)
        prep = model.named_steps["prepare"].named_transformers_
        numbers = prep["numbers"]
        fit = x.loc[train, numbers.feature_names_in_]
        np.testing.assert_allclose(numbers[0].statistics_, fit.median())
        np.testing.assert_allclose(numbers[1].mean_, fit.fillna(fit.median()).mean(), atol=1e-12)
        encoder = prep["categories"][-1]
        for key, levels in zip(cfg["categorical_features"], encoder.categories_, strict=True):
            self.assertEqual(set(levels), set(x.loc[train, key].dropna()))
        with threadpool_limits(limits=1):
            pred = bounded_prediction(model, x[test], cfg["normal_multiplier"])
        actual = y[test]
        surge = actual > cfg["normal_multiplier"]
        self.assertEqual(len(actual), report["test_rows"])
        self.assertEqual(surge.sum(), report["surge_test_rows"])
        for key, metric in (("mse", mean_squared_error), ("rmse", root_mean_squared_error),
                            ("r2", r2_score)):
            self.assertAlmostEqual(metric(actual, pred), report[key])
        for key, mask in (("surge_rmse", surge), ("base_rmse", ~surge)):
            self.assertAlmostEqual(root_mean_squared_error(actual[mask], pred[mask]), report[key])
