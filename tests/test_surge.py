"""Regression tests using synthetic data and the included offline artifacts."""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
from PySide6.QtWidgets import QApplication, QTableWidget
from src.dashboard import Dashboard, REPORTS
from src.dataset import load_quotes, partitions
from src.features import estimate


class DataTests(unittest.TestCase):
    def test_gap_keeps_same_time_together(self):
        times = pd.Series(pd.date_range("2020", periods=80, freq="30min", tz="UTC").repeat(2))
        train, test, folds = partitions(times, {"gap_hours": 1})
        self.assertGreaterEqual(times[test].min() - times[train].max(), pd.Timedelta(1, unit="h"))
        self.assertFalse((train & test).any())
        self.assertEqual((~(train | test)).sum(), 4)
        for fit, val in folds:
            train_times = times[train]
            self.assertGreaterEqual(train_times.iloc[val].min() - train_times.iloc[fit].max(),
                                    pd.Timedelta(1, unit="h"))

    def test_domain_duplicates_and_invalid_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            path.write_text("id,t,distance,price,y\n1,1,2,8,1\n2,1,2,8,1\n3,1,2,9,1\n"
                            "4,2,0,2,1.5\n5,3,2,3,0.5\n6,4,2,3,1\n", encoding="utf-8")
            cfg = dict(path=str(path), target_column="y", timestamp_column="t", timestamp_unit="s",
                       numeric_features=["distance"], categorical_features=[], normal_multiplier=1,
                       deduplicate_by_features=True)
            data, _, weather = load_quotes(cfg)
            self.assertEqual(len(data), 3)
            self.assertEqual(data.distance.isna().sum(), 1)
            self.assertEqual(data.attrs["cleaning"]["duplicates_ignoring_id"], 1)
            self.assertEqual(data.attrs["cleaning"]["additional_feature_matches"], 1)
            self.assertEqual(data.attrs["cleaning"]["below_base"], 1)
            self.assertEqual(weather, {})


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Dashboard()
        self.addCleanup(self.window.close)

    def test_examples_and_inputs(self):
        w = self.window
        self.assertEqual(len(w.examples), 2)
        w.preset(w.examples[0][2])
        self.assertEqual(round(w.result, 3), 1.0)
        w.preset(w.examples[1][2])
        self.assertGreater(w.result, 1.0)
        for key, value in [("distance", 0), ("wind", -1), ("pressure", 0), ("temp", "nan"),
                           ("humidity", 2), ("clouds", -1), ("hour", 24), ("weekday", 7),
                           ("destination", w.values["source"])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                estimate(w.bundle, dict(w.values, **{key: value}), w.options)
        w.fields["distance"].setText("0")
        self.assertIsNone(w.result)
        w.predict()
        w.switch_language()
        self.assertEqual(w.input_error, "distance")
        w.fields["distance"].setText("5000")
        w.predict()
        self.assertFalse(w.error.isHidden())

    def test_no_weather_or_surges(self):
        w = self.window
        w.config.pop("weather", None)
        w.report["weather_quality"] = {}
        w.report.update(surge_rmse=None, r2=None)
        for row in w.report["comparison"]:
            row.update(surge_rmse=None, surge_mae=None, r2=None)
        w.summary["hour"] = [None] * 24
        for _ in range(2):
            for i in range(4):
                w.navigate(i)
                if i == 2:
                    tables = w.centralWidget().findChildren(QTableWidget)
                    self.assertEqual(tables[0].rowCount(), len(w.report["comparison"]))
                    self.assertEqual(tables[0].item(0, tables[0].columnCount() - 1).text(), "—")
            w.switch_language()

    def test_reports_are_optional_for_predictions(self):
        with TemporaryDirectory() as tmp:
            shutil.copy2(REPORTS / "model.joblib", tmp)
            (Path(tmp) / "evaluation.json").write_text("{", encoding="utf-8")
            w = Dashboard(tmp)
            self.addCleanup(w.close)
            self.assertIn("evaluation.json", w.missing)
            self.assertIn("summary.json", w.missing)
            for i in [1, 2, 3, 0]:
                w.navigate(i)
            w.predict()
            self.assertGreaterEqual(w.result, 1)

    def test_chart_labels_do_not_shift(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for f in ("model.joblib", "summary.json", "evaluation.json"):
                shutil.copy2(REPORTS / f, tmp)
            charts = directory / "charts"
            charts.mkdir()
            shutil.copy2(REPORTS / "charts/05-correlations.png", charts)
            (charts / "00-unrelated.png").touch()
            w = Dashboard(directory)
            self.addCleanup(w.close)
            w.switch_language()
            w.navigate(1)
            from PySide6.QtWidgets import QPushButton
            buttons = {x.text() for x in w.centralWidget().findChildren(QPushButton) if x.isEnabled()}
            self.assertIn("Correlations", buttons)
            self.assertNotIn("Distribution", buttons)

    def test_artifacts_match(self):
        w = self.window
        self.assertFalse(w.missing)
        r = w.report
        self.assertEqual(w.config, r["configuration"])
        self.assertEqual(w.config, w.audit["configuration"])
        total = r["train_rows"] + r["test_rows"] + r["gap_rows"]
        self.assertEqual(total, sum(w.summary["distribution"].values()))
        self.assertEqual(total, w.audit["cleaning"]["clean_rows"])
        self.assertEqual(r["cv_rmse"], min(v["cv_rmse"] for v in r["candidates"]))
        for name in w.summary["charts"]:
            self.assertTrue((REPORTS / "charts" / name).is_file())
