"""Measure outliers on the same quote rows used by training."""
import json

import pandas as pd

from train import ROOT, load_quotes


def main():
    cfg = json.loads((ROOT / "config/dataset.json").read_text())
    data, numeric, _ = load_quotes(cfg, audit=True)
    stamps = data[cfg["timestamp_column"]]
    unique_times = stamps.drop_duplicates().reset_index(drop=True)
    train = stamps < unique_times.iloc[int(len(unique_times) * 0.8)]
    flagged_rows = pd.Series(False, index=data.index)
    results = []
    for name in numeric:
        values = data[name]
        q1, q3 = values[train].quantile([0.25, 0.75])
        low = q1 - 1.5 * (q3 - q1)
        high = q3 + 1.5 * (q3 - q1)
        flagged = (values < low) | (values > high)
        flagged_rows |= flagged
        invalid = pd.Series(False, index=data.index)
        if name in cfg.get("nonnegative_features", []) or name == "wind":
            invalid |= values < 0
        if name in ("humidity", "clouds"):
            invalid |= (values < 0) | (values > 1)
        if name == "pressure":
            invalid |= values <= 0
        results.append(dict(feature=name, minimum=values.min(), maximum=values.max(),
                            lower_fence=low, upper_fence=high, train_flags=int(flagged[train].sum()),
                            test_flags=int(flagged[~train].sum()), invalid_range=int(invalid.sum()),
                            missing=int(values.isna().sum())))
    output = ROOT / "reports/outliers.csv"
    pd.DataFrame(results).to_csv(output, index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print("Unique flagged quotes:", flagged_rows.sum(), "of", len(data))


if __name__ == "__main__":
    main()
