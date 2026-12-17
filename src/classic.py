"""Local surge prediction GUI using the fitted model and its training schema."""
import tkinter as tk
from tkinter import ttk


if __package__:
    from .features import estimate, range_warnings, nearest
    from .demo_examples import example_buttons
else:
    from features import estimate, range_warnings, nearest
    from demo_examples import example_buttons

TOKENS = {
    "bg": "#F1F5F9",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "border": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "hero_bg": "#0F172A",
    "hero_tile": "#1E293B",
    "hero_border": "#334155",
    "hero_text": "#FFFFFF",
    "hero_muted": "#CBD5E1",
    "hero_accent": "#60A5FA",
}

BADGES = {
    "ready": ("#1E293B", "#CBD5E1"),
    "normal": ("#064E3B", "#A7F3D0"),
    "moderate": ("#78350F", "#FDE68A"),
    "error": ("#7F1D1D", "#FECACA"),
}



def _configure_styles(root):
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    base_font = ("Segoe UI", 10)
    bold_font = ("Segoe UI", 10, "bold")

    style.configure(".", font=base_font, background=TOKENS["bg"], foreground=TOKENS["text"])
    style.configure("App.TFrame", background=TOKENS["bg"])
    style.configure("Card.TFrame", background=TOKENS["surface"])
    style.configure("Toolbar.TFrame", background=TOKENS["surface_alt"])

    style.configure("Title.TLabel", background=TOKENS["bg"], foreground=TOKENS["text"],
                    font=("Segoe UI", 16, "bold"))
    style.configure("Subtitle.TLabel", background=TOKENS["bg"], foreground=TOKENS["muted"],
                    font=("Segoe UI", 9))
    style.configure("Section.TLabel", background=TOKENS["surface"], foreground=TOKENS["accent"],
                    font=("Segoe UI", 10, "bold"))
    style.configure("PresetHint.TLabel", background=TOKENS["surface_alt"], foreground=TOKENS["muted"],
                    font=("Segoe UI", 9, "bold"))
    style.configure("Field.TLabel", background=TOKENS["surface"], foreground=TOKENS["text"],
                    font=("Segoe UI", 9, "bold"))

    style.configure("TEntry", fieldbackground=TOKENS["surface"], foreground=TOKENS["text"],
                    bordercolor=TOKENS["border"], lightcolor=TOKENS["border"],
                    darkcolor=TOKENS["border"], padding=(8, 6))
    style.map("TEntry",
              bordercolor=[("focus", TOKENS["accent"])],
              lightcolor=[("focus", TOKENS["accent"])])

    style.configure("TCombobox", fieldbackground=TOKENS["surface"], background=TOKENS["surface_alt"],
                    foreground=TOKENS["text"], arrowcolor=TOKENS["text"],
                    bordercolor=TOKENS["border"], lightcolor=TOKENS["border"],
                    darkcolor=TOKENS["border"], padding=(8, 6))
    style.map("TCombobox",
              fieldbackground=[("readonly", TOKENS["surface"])],
              selectbackground=[("readonly", TOKENS["surface"])],
              selectforeground=[("readonly", TOKENS["text"])],
              bordercolor=[("focus", TOKENS["accent"])],
              lightcolor=[("focus", TOKENS["accent"])])

    # Default TButton styled as secondary action (ready for preset buttons)
    style.configure("TButton", background=TOKENS["surface_alt"], foreground=TOKENS["text"],
                    bordercolor=TOKENS["border"], lightcolor=TOKENS["surface_alt"],
                    darkcolor=TOKENS["surface_alt"], font=bold_font, padding=(12, 8))
    style.map("TButton",
              background=[("pressed", "#CBD5E1"), ("active", "#E2E8F0")],
              bordercolor=[("focus", TOKENS["accent"])])

    style.configure("Accent.TButton", background=TOKENS["accent"], foreground="#FFFFFF",
                    bordercolor=TOKENS["accent"], lightcolor=TOKENS["accent"],
                    darkcolor=TOKENS["accent"], font=("Segoe UI", 11, "bold"), padding=(14, 10))
    style.map("Accent.TButton",
              background=[("pressed", "#1E40AF"), ("active", TOKENS["accent_hover"])],
              foreground=[("active", "#FFFFFF")],
              bordercolor=[("focus", "#0F172A")])


def build_window(bundle):
    root = tk.Tk()
    root.configure(bg=TOKENS["bg"])
    _configure_styles(root)

    cfg = bundle["config"]
    model_step = getattr(bundle["pipeline"], "named_steps", {}).get("model", bundle["pipeline"])
    model_name = type(model_step).__name__

    fields = {}
    variables = {}
    captions = {}
    language = tk.StringVar(value="العربية")
    result = tk.StringVar(value="")
    hero_value = tk.StringVar(value="—")
    badge_var = tk.StringVar(value="")
    tier_var = tk.StringVar(value="—")
    route_var = tk.StringVar(value="—")
    context_var = tk.StringVar(value="—")
    state = {"status": "ready"}

    def local(ar, en):
        return ar if language.get() == "العربية" else en

    labels = {
        "distance": "Distance (miles)",
        "temp": "Temperature (°F)",
        "wind": "Wind (mph)",
        "pressure": "Pressure (hPa)",
        "humidity": "Humidity (0–1)",
        "clouds": "Cloud cover (0–1)",
        "name": "Service tier",
        "source": "Pickup area",
        "destination": "Destination area",
        "hour": "Local hour (0–23)",
        "weekday": "Weekday (Mon=0 .. Sun=6)",
    }
    arabic = {
        "distance": "المسافة (ميل)",
        "temp": "الحرارة (فهرنهايت)",
        "wind": "الرياح (ميل/ساعة)",
        "pressure": "الضغط (هكتوباسكال)",
        "humidity": "الرطوبة (من 0 إلى 1)",
        "clouds": "الغطاء السحابي (من 0 إلى 1)",
        "name": "نوع الخدمة",
        "source": "منطقة الانطلاق",
        "destination": "الوجهة",
        "hour": "الساعة المحلية (0–23)",
        "weekday": "اليوم (الإثنين=0 .. الأحد=6)",
    }

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    canvas = tk.Canvas(root, bg=TOKENS["bg"], highlightthickness=0)
    canvas.grid(row=0, column=0, sticky="nsew")
    ybar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
    xbar = ttk.Scrollbar(root, orient="horizontal", command=canvas.xview)
    ybar.grid(row=0, column=1, sticky="ns")
    xbar.grid(row=1, column=0, sticky="ew")
    canvas.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
    shell = ttk.Frame(canvas, style="App.TFrame", padding=(20, 16))
    item = canvas.create_window((0, 0), anchor="nw", window=shell)

    def fit(event=None):
        canvas.itemconfigure(item, width=max(canvas.winfo_width(), shell.winfo_reqwidth()),
                             height=max(canvas.winfo_height(), shell.winfo_reqheight()))
        canvas.configure(scrollregion=canvas.bbox("all"))

    canvas.bind("<Configure>", fit)
    shell.bind("<Configure>", fit)
    shell.columnconfigure(0, weight=3)
    shell.columnconfigure(1, weight=2)
    shell.rowconfigure(1, weight=1)

    # Top bar: dashboard title + language selector
    topbar = ttk.Frame(shell, style="App.TFrame")
    topbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
    topbar.columnconfigure(0, weight=1)

    title_block = ttk.Frame(topbar, style="App.TFrame")
    title_block.grid(row=0, column=0, sticky="w")
    title_label = ttk.Label(title_block, style="Title.TLabel")
    title_label.grid(row=0, column=0, sticky="w")
    subtitle_label = ttk.Label(title_block, style="Subtitle.TLabel")
    subtitle_label.grid(row=1, column=0, sticky="w", pady=(2, 0))

    lang_frame = ttk.Frame(topbar, style="App.TFrame")
    lang_frame.grid(row=0, column=1, sticky="e")
    lang_caption = ttk.Label(lang_frame, style="Subtitle.TLabel")
    lang_caption.grid(row=0, column=0, padx=(0, 8))
    selector = ttk.Combobox(lang_frame, textvariable=language, values=["العربية", "English"],
                            state="readonly", width=11, cursor="hand2")
    selector.grid(row=0, column=1)

    # Left column: input form card
    form_outer = tk.Frame(shell, bg=TOKENS["border"], padx=1, pady=1)
    form_outer.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
    form_outer.columnconfigure(0, weight=1)
    form_outer.rowconfigure(0, weight=1)

    panel = ttk.Frame(form_outer, style="Card.TFrame", padding=(18, 16))
    panel.grid(row=0, column=0, sticky="nsew")
    panel.columnconfigure(0, weight=1)

    # Reserved two-button preset bar (ready for two side-by-side preset buttons in row=1, col=0 and col=1)
    preset_border = tk.Frame(panel, bg=TOKENS["border"], padx=1, pady=1)
    preset_border.grid(row=0, column=0, sticky="ew", pady=(0, 14))
    preset_border.columnconfigure(0, weight=1)

    presets_frame = ttk.Frame(preset_border, style="Toolbar.TFrame", padding=(12, 8))
    presets_frame.grid(row=0, column=0, sticky="ew")
    presets_frame.columnconfigure((0, 1), weight=1, uniform="presets")
    presets_frame.rowconfigure(1, minsize=38)
    preset_caption = ttk.Label(presets_frame, style="PresetHint.TLabel")
    preset_caption.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

    options = {**bundle["choices"], "hour": list(range(24)), "weekday": list(range(7))}
    all_fields = [*bundle["defaults"], *options]
    trip_keys = [*bundle["choices"], *cfg.get("numeric_features", []), "hour", "weekday"]
    trip_fields = [f for f in trip_keys if f in all_fields]
    trip_seen = set(trip_fields)
    weather_fields = [f for f in all_fields if f not in trip_seen]

    def _populate_section(parent, section_keys):
        cols = 3 if len(section_keys) >= 5 else 2
        grid = ttk.Frame(parent, style="Card.TFrame")
        grid.columnconfigure(tuple(range(cols)), weight=1, uniform="fields")
        for idx, field in enumerate(section_keys):
            r, c = divmod(idx, cols)
            pad_x = (0, 6) if c == 0 else ((6, 0) if c == cols - 1 else (6, 6))
            cell = ttk.Frame(grid, style="Card.TFrame")
            cell.grid(row=r, column=c, sticky="ew", padx=pad_x, pady=(0, 10))
            cell.columnconfigure(0, weight=1)
            captions[field] = ttk.Label(cell, style="Field.TLabel")
            captions[field].grid(row=0, column=0, sticky="w", pady=(0, 4))
            if field in options:
                widget = ttk.Combobox(cell, values=options[field], state="readonly", width=16)
                widget.current(1 if field == "destination" and len(options[field]) > 1 else 0)
            else:
                widget = ttk.Entry(cell, width=16)
                widget.insert(0, str(round(bundle["defaults"][field], 3)))
            variables[field] = tk.StringVar(value=widget.get())
            widget.configure(textvariable=variables[field])
            widget.grid(row=1, column=0, sticky="ew")
            fields[field] = widget
        return grid

    trip_header = ttk.Label(panel, style="Section.TLabel")
    trip_header.grid(row=1, column=0, sticky="w", pady=(0, 8))
    trip_grid = _populate_section(panel, trip_fields)
    trip_grid.grid(row=2, column=0, sticky="ew")

    weather_header = None
    if weather_fields:
        sep = tk.Frame(panel, bg=TOKENS["border"], height=1)
        sep.grid(row=3, column=0, sticky="ew", pady=(6, 12))
        weather_header = ttk.Label(panel, style="Section.TLabel")
        weather_header.grid(row=4, column=0, sticky="w", pady=(0, 8))
        weather_grid = _populate_section(panel, weather_fields)
        weather_grid.grid(row=5, column=0, sticky="ew")

    panel.rowconfigure(6, weight=1)

    # Right column: prominent dark slate prediction card
    card = tk.Frame(shell, bg=TOKENS["hero_bg"], padx=22, pady=20,
                    highlightbackground=TOKENS["hero_border"], highlightthickness=1)
    card.grid(row=1, column=1, sticky="nsew")
    card.columnconfigure(0, weight=1)
    card.rowconfigure(7, weight=1)

    eyebrow_row = tk.Frame(card, bg=TOKENS["hero_bg"])
    eyebrow_row.grid(row=0, column=0, sticky="ew")
    eyebrow_row.columnconfigure(0, weight=1)

    card_eyebrow = tk.Label(eyebrow_row, bg=TOKENS["hero_bg"], fg=TOKENS["hero_accent"],
                            font=("Segoe UI", 10, "bold"))
    card_eyebrow.grid(row=0, column=0, sticky="w")
    provider_tag = tk.Label(eyebrow_row, text=f'{cfg["company_value"]}  •  {cfg.get("timezone","UTC")}',
                            bg=TOKENS["hero_tile"], fg=TOKENS["hero_muted"],
                            font=("Segoe UI", 9, "bold"), padx=10, pady=3)
    provider_tag.grid(row=0, column=1, sticky="e")

    badge_label = tk.Label(card, textvariable=badge_var, font=("Segoe UI", 9, "bold"),
                           padx=12, pady=5)
    badge_label.grid(row=1, column=0, sticky="w", pady=(14, 6))

    hero_display = tk.Label(card, textvariable=hero_value, bg=TOKENS["hero_bg"],
                            fg=TOKENS["hero_text"], font=("Segoe UI", 40, "bold"))
    hero_display.grid(row=2, column=0, sticky="w", pady=(2, 2))

    result_label = tk.Label(card, textvariable=result, bg=TOKENS["hero_bg"],
                            fg=TOKENS["hero_muted"], font=("Segoe UI", 10, "bold"),
                            justify="left", wraplength=310, anchor="w")
    result_label.grid(row=3, column=0, sticky="ew", pady=(0, 16))

    card_divider = tk.Frame(card, bg=TOKENS["hero_border"], height=1)
    card_divider.grid(row=4, column=0, sticky="ew", pady=(0, 14))

    metrics_box = tk.Frame(card, bg=TOKENS["hero_tile"], padx=14, pady=12,
                           highlightbackground=TOKENS["hero_border"], highlightthickness=1)
    metrics_box.grid(row=5, column=0, sticky="ew")
    metrics_box.columnconfigure(1, weight=1)

    def _metric_row(row_idx, value_var):
        key_lbl = tk.Label(metrics_box, bg=TOKENS["hero_tile"], fg=TOKENS["hero_muted"],
                           font=("Segoe UI", 9))
        key_lbl.grid(row=row_idx, column=0, sticky="w", pady=4)
        val_lbl = tk.Label(metrics_box, textvariable=value_var, bg=TOKENS["hero_tile"],
                           fg=TOKENS["hero_text"], font=("Segoe UI", 9, "bold"),
                           anchor="e", justify="right")
        val_lbl.grid(row=row_idx, column=1, sticky="e", padx=(10, 0), pady=4)
        return key_lbl

    tier_key_lbl = _metric_row(0, tier_var)
    route_key_lbl = _metric_row(1, route_var)
    context_key_lbl = _metric_row(2, context_var)

    scope_note = tk.Label(card, bg=TOKENS["hero_bg"], fg=TOKENS["hero_muted"],
                          font=("Segoe UI", 8), justify="left", anchor="w", wraplength=310)
    scope_note.grid(row=8, column=0, sticky="sw", pady=(14, 0))

    def _apply_badge(status_key):
        state["status"] = status_key
        bg_col, fg_col = BADGES[status_key]
        badge_label.configure(bg=bg_col, fg=fg_col)
        texts = {
            "ready": local("جاهز لحساب التوقع", "Ready to estimate"),
            "normal": local("سعر اعتيادي (بدون ذروة)", "Normal pricing range"),
            "moderate": local("زيادة متوقعة", "Expected increase"),
            "error": local("تنبيه في المدخلات", "Input check required"),
        }
        badge_var.set(texts[status_key])

    def _refresh_preview():
        src = fields["source"].get() if "source" in fields else "—"
        dst = fields["destination"].get() if "destination" in fields else "—"
        route_var.set(f"{src}  →  {dst}")
        svc = fields["name"].get() if "name" in fields else cfg["company_value"]
        hr = fields["hour"].get() if "hour" in fields else "0"
        context_var.set(f"{svc}  •  {hr}:00")

    def _fail_validation(message):
        result.set(message)
        hero_value.set("—")
        tier_var.set("—")
        _refresh_preview()
        _apply_badge("error")

    def predict(event=None):
        try:
            row = {key: field.get() for key, field in fields.items()}
            if "source" in row and row["source"] == row.get("destination"):
                _fail_validation(local("اختار منطقة انطلاق مختلفة عن الوجهة.",
                                       "Choose different pickup and destination areas."))
                return
            row.update(hour=int(row["hour"]), weekday=int(row["weekday"]))
            normal = float(cfg["normal_multiplier"])
            value = estimate(bundle, row, options)
            warnings = range_warnings(bundle, row)
            level = nearest(bundle, value)
            text = local("معامل السعر المتوقع", "Estimated multiplier") + f"   {value:.3f}×"
            if level is not None:
                text += local("  •  أقرب فئة ", "  •  Nearest tier ") + f"{level:g}×"
            if warnings:
                text += "\n" + local("خارج نطاق التدريب ", "Outside training range ") + ", ".join(warnings)
            result.set(text)
            hero_value.set(f"{value:.3f}×")
            tier_var.set(f"{(value / normal - 1) * 100:.1f}%")
            _refresh_preview()
            _apply_badge("normal" if round(value, 3) == round(normal, 3) else "moderate")
        except (ValueError, OverflowError) as error:
            k = str(error)
            _fail_validation(local("راجع قيمة " + arabic.get(k, k), "Check " + labels.get(k,k)))

    button = ttk.Button(panel, text="Predict surge", style="Accent.TButton",
                        command=predict, cursor="hand2")
    button.grid(row=7, column=0, sticky="ew", pady=(14, 0))
    root.bind("<Return>", predict)
    presets = example_buttons(presets_frame, bundle, options, fields, predict)
    if not presets:
        preset_border.grid_remove()

    def translate(event=None):
        root.title(local("توقّع معامل السعر", "Surge prediction") + " | " + cfg["company_value"])
        title_label.configure(text=local("لوحة توقّع معامل السعر اللحظي",
                                         "Ride-Hailing Surge Multiplier Predictor"))
        subtitle_label.configure(text=local(
            "تقدير بحثي من بيانات تاريخية بالتوقيت المحلي",
            "Research estimate based on historical quotes and local time",
        ))
        lang_caption.configure(text=local("اللغة:", "Language:"))
        preset_caption.configure(text=local("سيناريوهات سريعة", "Quick presets"))
        for preset, arabic_text, english_text in presets:
            preset.configure(text=local(arabic_text, english_text))
        trip_header.configure(text=local("بيانات الرحلة والتوقيت", "Trip & local schedule"))
        if weather_header is not None:
            weather_header.configure(text=local("حالة الطقس عند الانطلاق", "Pickup weather conditions"))
        for key, label in captions.items():
            label.configure(text=local(arabic.get(key, key), labels.get(key, key.title())))
        button.configure(text=local("احسب التوقع", "Predict surge"))
        card_eyebrow.configure(text=local("بطاقة التوقع", "PREDICTION SUMMARY"))
        tier_key_lbl.configure(text=local("الزيادة عن الأساسي", "Above base"))
        route_key_lbl.configure(text=local("المسار", "Route"))
        context_key_lbl.configure(text=local("الخدمة والساعة", "Service & hour"))
        scope_note.configure(text=local(
            f"النموذج: {model_name}  •  بيانات تاريخية (بدون الزحام أو العرض اللحظي).",
            f"Model: {model_name}  •  Historical quotes (live traffic/supply unobserved).",
        ))
        if hero_value.get() != "—":
            predict()
            return
        reset()

    def reset(*args):
        result.set("")
        hero_value.set("—")
        tier_var.set("—")
        _refresh_preview()
        _apply_badge("ready")

    root.field_variables = variables  # Keep Tcl traces alive after build_window returns.
    for variable in variables.values():
        variable.trace_add("write", reset)
    selector.bind("<<ComboboxSelected>>", translate)
    translate()
    root.update_idletasks()
    width = min(max(940, shell.winfo_reqwidth()+24), root.winfo_screenwidth()-32)
    height = min(max(560, shell.winfo_reqheight()+24), root.winfo_screenheight()-96)
    root.geometry(f"{width}x{height}")
    return root, button, result
