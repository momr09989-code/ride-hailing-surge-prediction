"""Editable examples for the Boston Lyft model."""

from tkinter import ttk

EXAMPLES = (
    (
        "سعر عادي",
        "Regular fare",
        {"source": "Financial District", "destination": "Back Bay", "name": "Shared"},
    ),
    (
        "زيادة متوقعة",
        "Expected surge",
        {"source": "Northeastern University", "destination": "Back Bay", "name": "Lux"},
    ),
)

EXAMPLE_INPUTS = {
    "distance": 2.15,
    "temp": 40.63,
    "humidity": 0.73,
    "wind": 5.67,
    "clouds": 0.74,
    "pressure": 1008.42,
    "hour": 0,
    "weekday": 4,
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
        if all(value in options[key] for key, value in categories.items()):
            yield arabic, english, EXAMPLE_INPUTS | categories


def example_buttons(parent, bundle, options, fields, predict):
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
