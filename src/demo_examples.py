"""Editable examples for the Boston Lyft model."""


EXAMPLES = (
    (
        "سعر عادي",
        "Regular fare",
        {"source": "Back Bay", "destination": "Haymarket Square", "name": "Shared",
         "distance": 2.47, "temp": 38.53, "humidity": .76, "wind": 7.8, "clouds": .27,
         "pressure": 1022.36, "hour": 5, "weekday": 6},
    ),
    (
        "زيادة متوقعة",
        "Expected surge",
        {"source": "Back Bay", "destination": "Haymarket Square", "name": "Lux Black XL"},
    ),
)

EXAMPLE_INPUTS = {
    "distance": 2.96, "temp": 35.84, "humidity": .66, "wind": 10.81,
    "clouds": .78, "pressure": 1001.92, "hour": 23, "weekday": 0,
}


def available_examples(bundle, options):
    """Offer the Boston examples only when their fields fit the loaded model."""
    if bundle["config"]["company_value"] != "Lyft":
        return
    if set(bundle["defaults"]) != EXAMPLE_INPUTS.keys() - {"hour", "weekday"}:
        return
    if set(bundle["choices"]) != {"source", "destination", "name"}:
        return
    for arabic, english, categories in EXAMPLES:
        if all(value in options[key] for key, value in categories.items() if key in options):
            yield arabic, english, EXAMPLE_INPUTS | categories


def example_buttons(parent, bundle, options, fields, predict):
    from tkinter import ttk

    def load(values):
        for key, value in values.items():
            widget = fields[key]
            if key in options:
                widget.set(value)
            else:
                widget.delete(0, "end")
                widget.insert(0, str(value))
        predict()

    buttons = []
    for column, (arabic, english, values) in enumerate(available_examples(bundle, options)):
        button = ttk.Button(parent, command=lambda values=values: load(values))
        button.grid(row=1, column=column, sticky="ew", padx=4)
        parent.columnconfigure(column, weight=1)
        buttons.append((button, arabic, english))
    return buttons
