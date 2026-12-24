"""Bilingual desktop dashboard with offline inference."""
from pathlib import Path
import json
import sys

from PySide6.QtCore import Qt, QRectF, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QPushButton, QScrollArea, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView, QAbstractItemView,
    QSizePolicy, QToolTip,
)

import joblib
import pandas as pd

if __package__:
    from .demo_examples import available_examples
    from .features import estimate, range_warnings, nearest
else:
    from demo_examples import available_examples
    from features import estimate, range_warnings, nearest

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "reports"


STYLE = """
QWidget { color:#182541; font: 14px "Segoe UI"; }
QMainWindow, #body, QScrollArea { background:#f2f5fb; border:none; }
QFrame#card { background:white; border:1px solid #e2e7f1; border-radius:16px; }
QFrame#nav { background:#101833; }
QLabel { background:transparent; }
QLabel#title { font-size:24px; font-weight:700; }
QLabel#heading { font-size:18px; font-weight:600; }
QLabel#muted { color:#546684; }
QLabel#brand { font-size:21px; color:white; font-weight:700; }
QLabel#badge { color:#087665; background:#dcf8f1; padding:5px 12px; border-radius:12px; font-weight:600; }
QLabel#error { color:#ba1741; }
QPushButton { background:#f0eeff; color:#4434bc; padding:9px 15px; border:1px solid #e0defe; border-radius:9px; font-weight:600; }
QPushButton:hover { background:#ded9ff; }
QPushButton#base { color:#077963; background:#e8faf5; border-color:#bfeadd; }
QPushButton#base:hover { background:#cbf7ea; }
QPushButton#primary { color:white; background:#5745e5; border:none; padding:13px; }
QPushButton#primary:hover { background:#4434bd; }
QPushButton#tab { color:#c6d2ea; background:transparent; border:none; border-radius:0; border-bottom:3px solid transparent; padding:18px 14px; }
QPushButton#tab:checked, QPushButton#tab:hover { color:white; background:#202b4c; border-bottom-color:#998cff; }
QPushButton#language { color:white; background:#1e2949; border-color:#435173; }
QLineEdit, QComboBox { background:#f8faff; border:1px solid #dae1ee; border-radius:8px; padding:8px; min-height:20px; }
QLineEdit:focus, QComboBox:focus, QPushButton:focus { border:1px solid #897aff; }
QComboBox::drop-down { width:22px; border:none; }
QComboBox QAbstractItemView { background:white; selection-background-color:#5745e5; selection-color:white; }
QFrame#hero { border-radius:16px; background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #30259c,stop:1 #7765ff); }
QLabel#result { color:white; font-size:47px; font-weight:700; }
QLabel#white { color:white; font-size:16px; font-weight:600; }
QTableWidget { border:none; background:white; alternate-background-color:#f5f7fd; }
QHeaderView::section { background:#e9eefa; font-weight:600; padding:8px; border:none; }
QToolTip { background:#182541; color:white; padding:6px; }
"""


def label(text, name="", wrap=False):
    w = QLabel(str(text))
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    w.setAlignment(Qt.AlignLeading | Qt.AlignVCenter)
    w.setWordWrap(wrap)
    return w


def button(text, action, name=""):
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda checked=False: action())
    return b


def panel(name="card", horizontal=False, margin=18):
    frame = QFrame()
    frame.setObjectName(name)
    layout = QHBoxLayout(frame) if horizontal else QVBoxLayout(frame)
    layout.setContentsMargins(*([margin] * 4))
    layout.setSpacing(12)
    return frame, layout


class Choice(QComboBox):
    def wheelEvent(self, event):
        # Scrolling through extra weather fields must not change the route.
        event.ignore()


def metric(value, fmt=".4f"):
    return "—" if value is None or pd.isna(value) else format(value, fmt)


class HourChart(QWidget):
    def __init__(self, rates):
        super().__init__()
        self.rates = rates
        self.setMinimumHeight(132)
        self.setMouseTracking(True)

    def paintEvent(self, event):
        if not self.rates or self.width() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        step, height = self.width() / len(self.rates), self.height() - 27
        painter.setPen(QColor("#e7ebf6"))
        for i in range(1, 5):
            y = int(height * i / 4)
            painter.drawLine(0, y, self.width(), y)
        peak = max((v for v in self.rates if v is not None), default=0) or 1
        for i, rate in enumerate(self.rates):
            bar = height * (rate or 0) / peak
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#5845eb" if rate == peak else "#c4c1fa"))
            painter.drawRoundedRect(QRectF(i * step + 2, height - bar, max(1, step - 4), bar), 4, 4)
            if i % 2 == 0:
                painter.setPen(QColor("#526688"))
                painter.drawText(QRectF(i * step, height, step, 26), Qt.AlignCenter, str(i))

    def mouseMoveEvent(self, event):
        if not self.rates or not 0 <= event.position().x() < self.width():
            return
        i = int(event.position().x() / self.width() * len(self.rates))
        QToolTip.showText(event.globalPosition().toPoint(), f"{i:02}:00   {metric(self.rates[i], '.2%')}", self)


class Dashboard(QMainWindow):
    def __init__(self, reports=None):
        super().__init__()
        self.reports = Path(reports) if reports else REPORTS
        self.setWindowIcon(QIcon(str(HERE / "logo.svg")))
        self.setStyleSheet(STYLE)
        area = self.screen().availableGeometry()
        self.resize(min(1260, area.width() - 40), min(808, area.height() - 48))
        self.bundle = joblib.load(self.reports / "model.joblib")
        self.config = self.bundle["config"]
        self.options = dict(self.bundle["choices"], hour=list(range(24)), weekday=list(range(7)))
        self.examples = list(available_examples(self.bundle, self.options))
        self.values = dict(self.bundle["defaults"])
        self.values.update({k: v[0] for k, v in self.options.items()})
        self.result = None
        if self.examples:
            self.values.update(self.examples[0][2])
            self.result = estimate(self.bundle, self.values, self.options)
        zone = self.config.get("timezone", "UTC")
        self.setWindowTitle(f"SurgeScope   •   {self.config['company_value']}   ·   {zone}")
        self.missing = []
        self.report = self.read_json("evaluation.json", ("train_rows", "test_rows", "comparison",
                                      "by_multiplier", "model", "candidates", "test_start", "rmse"))
        self.summary = self.read_json("summary.json", ("hour", "distribution", "pickup", "service"))
        self.audit = self.read_json("data_audit.json", ("rows",))
        try:
            self.outliers = pd.read_csv(self.reports / "outliers.csv")
            required = ["feature", "minimum", "maximum", "lower_fence", "upper_fence",
                        "train_flags", "test_flags", "gap_flags", "invalid_range", "missing"]
            if "gap_flags" not in self.outliers:
                self.outliers["gap_flags"] = 0
            self.outliers = self.outliers[required]
        except (OSError, ValueError, KeyError):
            self.missing.append("outliers.csv")
            self.outliers = pd.DataFrame()
        if self.summary and self.report:
            total = sum(self.summary["distribution"].values())
            expected = self.report["train_rows"] + self.report["test_rows"] + self.report.get("gap_rows", 0)
            if total != expected:
                self.missing.append("summary.json")
                self.summary = {}
        self.input_error = None
        self.positions = {}
        self.scroll = None
        self.ar = True
        self.expanded = False
        self.page = 0
        self.render()

    def read_json(self, name, keys):
        try:
            data = json.loads((self.reports / name).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or any(data.get(k) is None for k in keys):
                raise ValueError(name)
            if data.get("configuration", self.config) != self.config:
                raise ValueError(name)
            if name == "summary.json":
                if not isinstance(data["hour"], list) or any(
                        x is not None and not isinstance(x, (int, float)) for x in data["hour"]):
                    raise ValueError(name)
                for field in ("distribution", "pickup", "service"):
                    if not isinstance(data[field], dict) or any(
                            not isinstance(x, (int, float)) for x in data[field].values()):
                        raise ValueError(name)
            if name == "evaluation.json":
                for key in ("train_rows", "test_rows", "gap_rows"):
                    if not isinstance(data.get(key, 0), int):
                        raise ValueError(name)
                for key, fields in (("comparison", ("model", "cv_rmse")),
                                    ("candidates", ("model", "settings", "cv_rmse")),
                                    ("by_multiplier", ("actual", "count", "rmse"))):
                    if not isinstance(data[key], list) or any(
                            not isinstance(row, dict) or any(row.get(k) is None for k in fields)
                            for row in data[key]):
                        raise ValueError(name)
            return data
        except (OSError, ValueError):
            self.missing.append(name)
            return {}

    def t(self, ar, en):
        return ar if self.ar else en

    def switch_language(self):
        self.positions[self.page] = self.scroll.verticalScrollBar().value()
        self.ar = not self.ar
        self.render()

    def navigate(self, index):
        self.positions[self.page] = self.scroll.verticalScrollBar().value()
        self.page = index
        self.render()

    def render(self):
        t = self.t
        self.setLayoutDirection(Qt.RightToLeft if self.ar else Qt.LeftToRight)
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        header, nav = panel("nav", True, 0)
        nav.setContentsMargins(24, 0, 24, 0)
        logo = QSvgWidget(str(HERE / "logo.svg"))
        logo.setFixedSize(35, 35)
        nav.addWidget(logo)
        nav.addWidget(label("SurgeScope", "brand"))
        nav.addStretch()
        titles = t(["توقع السعر", "تحليل البيانات", "النماذج", "جودة البيانات"],
                   ["Prediction", "Analytics", "Models", "Data quality"])
        for i, title in enumerate(titles):
            tab = button(title, lambda i=i: self.navigate(i), "tab")
            tab.setCheckable(True)
            tab.setChecked(i == self.page)
            nav.addWidget(tab)
        nav.addStretch()
        nav.addWidget(button(t("English", "العربية"), self.switch_language, "language"))
        outer.addWidget(header)
        scroll = self.scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body, self.content = panel("body", margin=20)
        self.content.setContentsMargins(28, 16, 28, 16)
        title = QHBoxLayout()
        title.addWidget(label(titles[self.page] if self.page else t("توقع معامل السعر", "Predict a fare multiplier"), "title"))
        title.addStretch()
        zone = self.config.get("timezone", "UTC")
        title.addWidget(label(f"●   {self.config['company_value']}   ·   {zone}", "badge"))
        self.content.addLayout(title)
        if self.missing:
            self.content.addWidget(label(t("ملفات ناقصة أو غير متوافقة. أعد توليد التقارير  ",
                                           "Missing or incompatible files. Regenerate reports  ") +
                                         ", ".join(self.missing), "error", True))
        if self.report:
            self.metrics()
        if not self.page or (self.report and (self.page != 1 or self.summary)):
            [self.home, self.analytics, self.models, self.quality][self.page]()
        else:
            self.content.addWidget(label(t("التقرير غير متاح. تقدر تستخدم صفحة التوقع.",
                                           "Report unavailable. You can still use Prediction."), "heading"))
        self.content.addWidget(label(t("تقديرات بحثية مبنية على بيانات تاريخية. الأسعار الفعلية قد تختلف.",
                                       "Research estimates based on historical quotes. Actual prices may differ."), "muted"))
        self.content.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self.setCentralWidget(root)
        def restore():
            if self.scroll is scroll:
                scroll.verticalScrollBar().setValue(self.positions.get(self.page, 0))
        QTimer.singleShot(0, restore)

    def metrics(self):
        r, t = self.report, self.t
        total = r["train_rows"] + r["test_rows"] + r.get("gap_rows", 0)
        normal = self.summary.get("distribution", {}).get(str(float(self.config["normal_multiplier"])), 0)
        rate = 1-normal/total if self.summary and total else None
        stats = [(t("عروض بعد التنظيف", "Clean quotes"), f"{total:,}"),
                 (t("نسبة الزيادات", "Surge rate"), metric(rate, ".2%")),
                 (t("النموذج المختار", "Selected model"), r["model"]), ("Test RMSE", metric(r.get("rmse")))]
        if self.page == 2:
            stats = [(k, metric(r.get(v))) for k, v in [
                ("CV RMSE", "cv_rmse"), ("Test R²", "r2"), ("Surge RMSE", "surge_rmse"),
                ("Baseline RMSE", "baseline_test_rmse")]]
        elif self.page == 3:
            matches = (r.get("weather_quality") or {}).get("matched_quotes")
            stats = [(t("المصدر الكامل", "Raw rows"), metric(self.audit.get("rows"), ",")),
                     (t("التدريب", "Training"), f"{r['train_rows']:,}"),
                     (t("الاختبار", "Test"), f"{r['test_rows']:,}"),
                     (t("عروض مرتبطة بالطقس", "Weather matches"), metric(matches, ","))]
        row = QHBoxLayout()
        for k, v in stats:
            box, layout = panel(margin=13)
            layout.setSpacing(2)
            layout.addWidget(label(k, "muted"))
            layout.addWidget(label(v, "title"))
            row.addWidget(box, 1)
        self.content.addLayout(row)


    def field_names(self):
        t = self.t
        return dict(source=t("من", "Pickup"), destination=t("إلى", "Destination"),
                    name=t("الخدمة", "Service"), distance=t("المسافة بالميل", "Distance (mi)"),
                    hour=t("الساعة المحلية", "Local hour"), weekday=t("اليوم", "Weekday"),
                    temp=t("الحرارة °F", "Temperature °F"), humidity=t("الرطوبة (0–1)", "Humidity (0–1)"),
                    wind=t("الرياح بالميل/ساعة", "Wind (mph)"), clouds=t("السحب (0–1)", "Clouds (0–1)"),
                    pressure=t("الضغط hPa", "Pressure hPa"))

    def form(self, keys):
        container = QWidget()
        grid = QGridLayout(container)
        grid.setContentsMargins(0, 0, 0, 0)
        days = self.t("الإثنين الثلاثاء الأربعاء الخميس الجمعة السبت الأحد",
                      "Monday Tuesday Wednesday Thursday Friday Saturday Sunday").split()
        for i, key in enumerate(keys):
            caption = self.field_names().get(key, key)
            if key in self.options:
                field = Choice()
                for v in self.options[key]:
                    text = days[v] if key == "weekday" else f"{v:02}:00" if key == "hour" else str(v)
                    field.addItem(text, v)
                field.setCurrentIndex(field.findData(self.values[key]))
                field.currentIndexChanged.connect(lambda _, k=key, f=field: self.edit(k, f.currentData()))
            else:
                field = QLineEdit(str(self.values[key]))
                field.textChanged.connect(lambda text, k=key: self.edit(k, text))
                field.returnPressed.connect(self.predict)
            field.setLayoutDirection(Qt.LeftToRight)
            field.setAccessibleName(caption)
            self.fields[key] = field
            grid.addWidget(label(caption, "muted"), i//2*2, i%2)
            grid.addWidget(field, i//2*2+1, i%2)
        for i in range(2):
            grid.setColumnStretch(i, 1)
        return container

    def home(self):
        t = self.t
        row = QHBoxLayout()
        row.setSpacing(16)
        self.content.addLayout(row)
        box, layout = panel()
        row.addWidget(box, 10, Qt.AlignTop)
        layout.addWidget(label(t("تفاصيل الرحلة", "Trip details"), "heading"))
        presets = QHBoxLayout()
        for i, (ar, en, values) in enumerate(self.examples):
            presets.addWidget(button(t(ar, en), lambda v=values: self.preset(v), "base" if not i else "surge"))
        layout.addLayout(presets)
        self.fields = {}
        main = [k for k in ("source", "destination", "name", "distance", "weekday", "hour") if k in self.values]
        layout.addWidget(self.form(main))
        self.weather = self.form([k for k in self.values if k not in main])
        self.toggle = button(t("الطقس والمدخلات الإضافية", "Weather & extra inputs"), self.toggle_weather)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(self.expanded)
        if not (set(self.values)-set(main)):
            self.toggle.hide()
        self.toggle_weather()
        layout.addWidget(self.toggle)
        layout.addWidget(self.weather)
        layout.addWidget(button(t("احسب التوقع", "Predict multiplier"), self.predict, "primary"))
        self.error = label("", "error", True)
        self.error.hide()
        layout.addWidget(self.error)

        right = QVBoxLayout()
        row.addLayout(right, 12)
        hero, hero_layout = panel("hero", True, 0)
        info = QVBoxLayout()
        info.setContentsMargins(20, 20, 20, 20)
        info.addWidget(label(t("معامل السعر المتوقع", "Estimated multiplier"), "white"))
        self.value = label("", "result")
        info.addWidget(self.value)
        self.delta = label("", "badge")
        self.delta.setAlignment(Qt.AlignCenter)
        info.addWidget(self.delta)
        hero_layout.addLayout(info, 5)
        city = QSvgWidget(str(HERE / "boston.svg"))
        city.renderer().setAspectRatioMode(Qt.KeepAspectRatio)
        city.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        city.setMinimumSize(190, 150)
        hero_layout.addWidget(city, 7)
        right.addWidget(hero)
        self.tier = label("", "muted", True)
        right.addWidget(self.tier)
        self.refresh()
        if self.input_error:
            self.show_error()
        if not self.summary or not any(x is not None for x in self.summary["hour"]):
            right.addWidget(label(t("التحليل بالساعة غير متاح", "Hourly analysis unavailable"), "muted"))
            right.addStretch()
            return
        card, chart = panel()
        top = QHBoxLayout()
        rates = self.summary["hour"]
        peak = max(x for x in rates if x is not None)
        top.addWidget(label(t("نسبة الزيادة حسب الساعة", "Surge rate by hour"), "heading"))
        top.addStretch()
        top.addWidget(label(f"{rates.index(peak):02}:00   ·   {peak:.2%}", "badge"))
        chart.addLayout(top)
        chart.addWidget(label(t("كل العروض • مرّر المؤشر فوق العمود لعرض النسبة",
                                "All quotes • hover over a bar for details"), "muted", True))
        chart.addWidget(HourChart(rates))
        right.addWidget(card)
        right.addStretch()

    def toggle_weather(self):
        self.expanded = self.toggle.isChecked()
        self.weather.setVisible(self.expanded)
        self.toggle.setText(("−   " if self.expanded else "+   ") +
                            self.t("الطقس والمدخلات الإضافية", "Weather & extra inputs"))

    def edit(self, key, value):
        self.values[key] = value
        self.result = None
        self.input_error = None
        self.error.hide()
        self.refresh()

    def preset(self, values):
        for key, value in values.items():
            field = self.fields[key]
            if key in self.options:
                field.setCurrentIndex(field.findData(value))
            else:
                field.setText(str(value))
        self.predict()

    def refresh(self):
        self.tier.clear()
        if self.result is None:
            self.value.setText("—")
            self.delta.setText(self.t("اضغط احسب التوقع", "Run prediction"))
        else:
            self.value.setText(f"{self.result:.3f}×")
            level = nearest(self.bundle, self.result)
            if level is not None:
                self.tier.setText(self.t("أقرب معامل مرصود في التدريب  ", "Nearest observed training level  ") +
                                  f"{level:g}×")
            outside = range_warnings(self.bundle, self.values)
            if outside:
                self.error.setText(self.t("تنبيه، خارج نطاق التدريب  ", "Outside training range  ") +
                                   ", ".join(self.field_names().get(k, k) for k in outside))
                self.error.show()
            change = self.result/self.config["normal_multiplier"] - 1
            self.delta.setText(self.t("الزيادة  ", "Increase  ") + f"\u200e{change:.1%}")

    def show_error(self):
        key = self.input_error
        if key == "route":
            msg = self.t("اختار وجهة مختلفة عن نقطة الانطلاق.", "Choose a different destination.")
        else:
            msg = self.t("راجع قيمة ", "Check ") + self.field_names().get(key, key)
            if key in ("pressure", "distance"):
                msg += self.t("، لازم تكون أكبر من صفر", " (must be positive)")
            if key not in ("source", "destination", "name", "distance", "hour", "weekday"):
                self.toggle.setChecked(True)
                self.toggle_weather()
        self.error.setText(msg)
        self.error.show()

    def predict(self):
        self.error.hide()
        self.input_error = None
        try:
            self.result = estimate(self.bundle, self.values, self.options)
        except (ValueError, TypeError, OverflowError) as exc:
            self.result = None
            self.input_error = str(exc)
            self.show_error()
        self.refresh()

    def table(self, title, headers, rows):
        box, layout = panel()
        layout.addWidget(label(title, "heading"))
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignCenter)
                if row[0] == self.report["model"]:
                    item.setBackground(QColor("#dfddff"))
                    item.setForeground(QColor("#3928b0"))
                table.setItem(i, j, item)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setMinimumSectionSize(92)
        table.resizeRowsToContents()
        table.setFixedHeight(min(620, header.sizeHint().height() + table.verticalHeader().length() +
                                 table.horizontalScrollBar().sizeHint().height() + 8))
        layout.addWidget(table)
        self.content.addWidget(box)

    def analytics(self):
        t = self.t
        row = QHBoxLayout()
        for field, title in [("pickup", t("الزيادة حسب منطقة الانطلاق", "Surge by pickup")),
                             ("service", t("الزيادة حسب الخدمة", "Surge by service"))]:
            box, layout = panel()
            layout.addWidget(label(title, "heading"))
            data = self.summary[field]
            if not data:
                layout.addWidget(label(t("غير متاح", "Unavailable"), "muted"))
            for name, rate in sorted(data.items(), key=lambda x: -x[1]):
                line = QHBoxLayout()
                line.addWidget(label(name))
                line.addStretch()
                if self.summary.get("rate_unit") == "fraction":
                    rate *= 100
                line.addWidget(label(f"{rate:.2f}%", "muted"))
                layout.addLayout(line)
            row.addWidget(box, 1, Qt.AlignTop)
        self.content.addLayout(row)
        box, layout = panel()
        layout.addWidget(label(t("الرسومات البيانية • اضغط للعرض", "Charts • click to open"), "heading"))
        charts = QGridLayout()
        names = t(["توزيع المعامل", "الزيادة حسب الساعة", "خطأ التوقع", "مناطق الانطلاق", "الارتباطات"],
                  ["Distribution", "By hour", "Prediction error", "By pickup", "Correlations"])
        files = ["01-surge-distribution.png", "02-surge-by-hour.png", "03-error-by-multiplier.png",
                 "04-pickup.png", "05-correlations.png"]
        for i, (filename, name) in enumerate(zip(files, names)):
            path = self.reports / "charts" / filename
            btn = button(name, lambda p=path, n=name: self.chart(p, n))
            if filename not in self.summary.get("charts", files) or not path.is_file():
                btn.setText(name + "  —")
                btn.setEnabled(False)
            charts.addWidget(btn, i//3, i%3)
        layout.addLayout(charts)
        self.content.addWidget(box)
        counts = self.summary["distribution"]
        self.table(t("توزيع الأسعار وخطأ الاختبار", "Distribution & test error"),
                   t(["المعامل", "الكل", "الاختبار", "RMSE"], ["Multiplier", "All", "Test", "RMSE"]),
                   [[f"{x['actual']}×", metric(counts.get(str(x["actual"])), ","), f"{x['count']:,}", f"{x['rmse']:.4f}"]
                    for x in self.report["by_multiplier"]])

    def chart(self, path, title):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        size = self.screen().availableGeometry().size() * 0.85
        image = QLabel()
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            image.setText(self.t("تعذّر فتح الرسم", "Unable to load chart"))
        else:
            image.setPixmap(pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        QVBoxLayout(dialog).addWidget(image)
        dialog.exec()
        dialog.deleteLater()

    def models(self):
        t, r = self.t, self.report
        gap = r.get("gap_hours", 0)
        floor = self.config["normal_multiplier"]
        self.content.addWidget(label(t(
            f"الاختيار حسب أقل متوسط RMSE في التحقق الزمني. فاصل {gap:g} ساعة. أقل معامل {floor:g}×.",
            f"Ranked by temporal validation RMSE. Gap {gap:g} h. Minimum multiplier {floor:g}×."), "muted", True))
        rows = sorted(r["comparison"], key=lambda x: x["cv_rmse"])
        self.table(t("مقارنة النماذج", "Model comparison"),
                   [t("النموذج", "Model"), t("صفوف التدريب", "Fit rows"), "CV RMSE", "CV SD", "Test RMSE", "MSE", "MAE", "R²", "Surge RMSE"],
                   [[x["model"], metric(x.get("fit_rows"), ","), *[metric(x.get(k)) for k in
                    ("cv_rmse", "cv_std", "rmse", "mse", "mae", "r2", "surge_rmse")]] for x in rows])
        threshold = r.get("false_surge_threshold", floor * 1.1)
        self.content.addWidget(label(t(
            f"الإنذار الخاطئ هو توقع أكبر من {threshold:g}× مع سعر عادي. الشرطة تعني أن المقياس غير متاح.",
            f"False surge means a prediction above {threshold:g}× for a base quote. A dash means unavailable."), "muted", True))
        self.table(t("الأداء حسب نوع العرض", "Errors by quote type"),
                   [t("النموذج", "Model"), "Base RMSE", "Surge MAE", "False surge"],
                   [[x["model"], metric(x.get("base_rmse")), metric(x.get("surge_mae")),
                     metric(x.get("false_surge_rate"), ".2%")] for x in rows])
        self.table(t("كل تجارب الضبط", "All tuning trials"),
                   [t("النموذج", "Model"), t("الإعدادات", "Parameters"), "CV RMSE"],
                   [[x["model"], json.dumps(x["settings"]), f"{x['cv_rmse']:.4f}"] for x in r["candidates"]])

    def quality(self):
        t = self.t
        box, layout = panel()
        layout.addWidget(label(t("من المصدر للتدريب", "From source to training"), "heading"))
        r = self.report
        clean = r.get("cleaning", {})
        if clean:
            raw, kept = clean["selected_rows"], clean["clean_rows"]
            layout.addWidget(label(t(f"قبل التنظيف {raw:,} عرض. بعد التنظيف {kept:,} عرض. استُبعد {raw-kept:,}.",
                                     f"Selected {raw:,} quotes. Clean rows {kept:,}. Removed {raw-kept:,}."), "muted", True))
        gap = r.get("gap_rows", 0)
        layout.addWidget(label(t(f"الفاصل الزمني يستبعد {gap:,} عرض من التدريب والاختبار. الاختبار يبدأ ",
                                 f"The time gap excludes {gap:,} quotes from training and testing. Test starts ") +
                               r["test_start"][:16], "muted", True))
        weather = self.config.get("weather")
        if weather:
            hours = weather["max_age_hours"]
            layout.addWidget(label(t(f"نستخدم آخر رصد طقس خلال {hours} ساعة سابقة.",
                                     f"Last weather observation within {hours} hours."), "muted"))
        else:
            layout.addWidget(label(t("التدريب بدون بيانات طقس.", "Weather is disabled."), "muted"))
        self.content.addWidget(box)
        if self.outliers.empty:
            return
        self.table(t("فحص القيم الشاذة", "Outlier audit"),
                   t(["المدخل", "الأدنى", "الأعلى", "الحد الأدنى", "الحد الأعلى", "شاذ تدريب", "شاذ اختبار", "الفاصل", "غير صالح", "مفقود"],
                     ["Feature", "Min", "Max", "Low fence", "High fence", "Train flags", "Test flags", "Gap flags", "Invalid", "Missing"]),
                   [[self.field_names().get(k, k), *values] for k, *values in self.outliers.round(3).itertuples(index=False, name=None)])
        self.content.addWidget(label(t("حدود IQR محسوبة على التدريب. احتفظنا بالقيم النادرة المعقولة. نفس العرض ممكن يظهر في أكتر من صف.",
                                       "IQR fences fitted on training data. Plausible extremes retained. Flags can overlap."), "muted", True))


def run(reports=None):
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Dashboard(reports)
    window.show()
    return app.exec()
