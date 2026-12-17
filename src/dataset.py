"""Shared quote cleaning, weather alignment and chronological splits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]


def load_quotes(cfg, *, audit=False):
    data = pd.read_csv(ROOT / cfg["path"])
    if cfg.get("company_column"):
        data = data.loc[data[cfg["company_column"]].eq(cfg["company_value"])].copy()
    target = cfg["target_column"]
    stamp = cfg["timestamp_column"]
    data[target] = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
    data[stamp] = pd.to_datetime(data[stamp], unit=cfg["timestamp_unit"], utc=True, errors="coerce")
    floor = cfg["normal_multiplier"]
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("normal_multiplier must be positive")
    counts = {"selected_rows": len(data), "invalid_stamp": int(data[stamp].isna().sum()),
              "missing_target": int(data[target].isna().sum()),
              "below_base": int(data[target].lt(floor).sum())}
    data = data.loc[data[stamp].notna() & data[target].ge(floor)].sort_values(stamp, kind="stable")
    counts["valid_rows"] = len(data)
    ids = cfg.get("identifier_columns", ["id"])
    data = data.drop_duplicates(subset=data.columns.difference(ids))
    counts["duplicates_ignoring_id"] = counts["valid_rows"] - len(data)
    domain = list(dict.fromkeys([stamp, target, *cfg["numeric_features"], *cfg["categorical_features"]]))
    if cfg.get("weather"):
        loc = cfg["weather"]["ride_location"]
        if loc not in domain:
            domain.append(loc)
    counts["additional_feature_matches"] = int(data.duplicated(domain).sum())
    if cfg.get("deduplicate_by_features", False):
        data = data.drop_duplicates(domain)
    counts["clean_rows"] = len(data)
    if data.empty:
        raise ValueError("No valid quotes for the configured company, target and timestamps")
    data = data.reset_index(drop=True)
    numeric = cfg["numeric_features"].copy()
    weather = cfg.get("weather")
    weather_quality = {}
    if weather:
        obs = pd.read_csv(ROOT / weather["path"])
        obs["observed_at"] = pd.to_datetime(obs[weather["time"]], unit=weather["unit"], utc=True, errors="coerce")
        raw_quality = {"rows":len(obs), "missing_by_column":obs.isna().sum().to_dict(),
                       "start":str(obs.observed_at.min()), "end":str(obs.observed_at.max()),
                       "overlaps_quotes": bool(obs.observed_at.min() <= data[stamp].max() and
                                               obs.observed_at.max() >= data[stamp].min())}
        obs = obs.dropna(subset=[weather["station"], "observed_at"])
        obs = obs.rename(columns={weather["station"]: weather["ride_location"]})
        fields = [weather["ride_location"], "observed_at"] + weather["features"]
        obs_keys = [weather["ride_location"], "observed_at"]
        duplicates = int(obs.duplicated(obs_keys).sum())
        obs = obs.drop_duplicates(obs_keys, keep="last")
        data = pd.merge_asof(data, obs[fields].sort_values("observed_at"), left_on=stamp,
                             right_on="observed_at", by=weather["ride_location"], direction="backward",
                             tolerance=pd.Timedelta(weather["max_age_hours"], unit="h"))
        weather_quality = {
            "matched_quotes": int(data["observed_at"].notna().sum()),
            "unmatched_quotes": int(data["observed_at"].isna().sum()),
            "duplicate_station_times": duplicates,
            "raw": raw_quality,
            "missing_inputs_after_join": data[weather["features"]].isna().sum().to_dict(),
        }
        numeric.extend(weather["features"])
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for column in cfg["categorical_features"]:
        data[column] = data[column].map(str, na_action="ignore")
    data.attrs["cleaning"] = counts
    if not audit:
        for key in numeric:
            data.loc[invalid_mask(data[key], key, cfg), key] = np.nan
    return data, numeric, weather_quality


def invalid_mask(values, key, cfg):
    if key in ("humidity", "clouds"):
        return values.notna() & ~values.between(0, 1)
    if key in ("pressure", "distance"):
        return values <= 0
    if key == "wind" or key in cfg.get("nonnegative_features", []):
        return values < 0
    return pd.Series(False, index=values.index)


def partitions(times, cfg):
    unique = pd.Index(times.drop_duplicates())
    cut = int(len(unique)*0.8)
    if cut < 4:
        raise ValueError("Need at least five distinct timestamps")
    gap = pd.Timedelta(float(cfg.get("gap_hours", 0)), unit="h")
    if pd.isna(gap) or gap < pd.Timedelta(0, unit="s"):
        raise ValueError("gap_hours cannot be negative")
    test = (times >= unique[cut]).to_numpy()
    train = (times < unique[cut] - gap).to_numpy()
    train_times = times[train]
    available = train_times.drop_duplicates().reset_index(drop=True)
    if len(available) < 4:
        raise ValueError("Not enough training timestamps after gap. Reduce gap_hours.")
    folds = []
    for _, v in TimeSeriesSplit(n_splits=3).split(available):
        start, end = available.iloc[v[0]], available.iloc[v[-1]]
        fit = np.flatnonzero(train_times < start - gap)
        if len(fit) == 0:
            raise ValueError("Empty validation training window. Reduce gap_hours.")
        folds.append((fit, np.flatnonzero(train_times.between(start, end))))
    return train, test, folds
