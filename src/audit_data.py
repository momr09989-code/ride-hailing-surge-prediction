"""Audit the source data before selecting a training cohort."""
import json
import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from .dataset import load_quotes
else:
    from dataset import load_quotes

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/data_audit.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    frame = pd.read_csv(ROOT / config["path"])
    target_column = config["target_column"]
    company_column = config.get("company_column")
    features = config["numeric_features"] + config["categorical_features"]
    required = [target_column, config["timestamp_column"]] + features
    if company_column:
        required.append(company_column)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Configured columns missing from dataset: {missing}")
    forbidden = set(config["excluded_columns"]) | {target_column}
    if forbidden.intersection(features):
        raise ValueError("Features include the target or an excluded column")
    companies = {}
    groups = frame.groupby(company_column, dropna=False) if company_column else [(config["company_value"], frame)]
    for company, rows in groups:
        target = pd.to_numeric(rows[target_column], errors="coerce")
        companies[company] = {
            "rows": len(rows),
            "missing_target": int(target.isna().sum()),
            "unique_target_values": int(target.nunique()),
            "surge_rows": int(target.gt(config["normal_multiplier"]).sum()),
            "target_distribution": target.value_counts().sort_index().to_dict(),
            "has_target_variation": bool(target.nunique() > 1),
        }
    selected = companies.get(config["company_value"])
    blockers = []
    if selected is None:
        blockers.append("Selected company has no records")
    elif not selected["has_target_variation"]:
        blockers.append("Selected company has a constant or empty target")
    quality, cleaning = {}, {}
    if selected:
        try:
            quotes, _, quality = load_quotes(config, audit=True)
            cleaning = quotes.attrs["cleaning"]
            if "distance" in quotes:
                cleaning["zero_distance"] = int(quotes.distance.eq(0).sum())
            if quotes[target_column].nunique() < 2:
                blockers.append("Target has no variation after cleaning")
        except (KeyError, ValueError, OSError) as error:
            blockers.append(str(error))
    report = {
        "cleaning": cleaning, "weather_quality": quality,
        "configuration": config,
        "selected_company": config["company_value"],
        "training_blockers": blockers,
        "rows": len(frame),
        "columns": list(frame.columns),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_by_column": frame.isna().sum().to_dict(),
        "companies": companies,
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(companies, indent=2))
    print("Training blockers:", blockers)


if __name__ == "__main__":
    main()
