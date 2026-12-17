"""Measure outliers on the same quote rows used by training."""
import json

import pandas as pd

import argparse
from pathlib import Path
if __package__:
    from .dataset import ROOT, load_quotes, invalid_mask, partitions
else:
    from dataset import ROOT, load_quotes, invalid_mask, partitions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"config/dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT/"reports")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    args.output.mkdir(exist_ok=True, parents=True)
    data, numeric, _ = load_quotes(cfg, audit=True)
    stamps = data[cfg["timestamp_column"]]
    train, test, _ = partitions(stamps, cfg)
    gap = ~(train | test)
    flagged_rows = pd.Series(False, index=data.index)
    results = []
    for name in numeric:
        raw = data[name]
        invalid = invalid_mask(raw, name, cfg)
        values = raw.mask(invalid)
        q1, q3 = values[train].quantile([0.25, 0.75])
        low = q1 - 1.5 * (q3 - q1)
        high = q3 + 1.5 * (q3 - q1)
        flagged = (values < low) | (values > high)
        flagged_rows |= flagged
        results.append(dict(feature=name, minimum=values.min(), maximum=values.max(),
                            lower_fence=low, upper_fence=high, train_flags=int(flagged[train].sum()),
                            test_flags=int(flagged[test].sum()),
                            gap_flags=int(flagged[gap].sum()), invalid_range=int(invalid.sum()),
                            missing=int(raw.isna().sum())))
    output = args.output / "outliers.csv"
    counts = dict(rows=len(data), unique_flags=int(flagged_rows.sum()),
                  train_flags=int(flagged_rows[train].sum()), test_flags=int(flagged_rows[test].sum()),
                  gap_flags=int(flagged_rows[gap].sum()))
    (args.output/"outlier_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(output, index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print("Unique flagged quotes:", flagged_rows.sum(), "of", len(data))


if __name__ == "__main__":
    main()
