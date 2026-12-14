"""Compare regressors on chronological folds, then evaluate the selected pipeline."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, RobustScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]


def load_quotes(cfg):
    data = pd.read_csv(ROOT / cfg["path"]).drop_duplicates()
    if cfg["company_column"]:
        data = data.loc[data[cfg["company_column"]].eq(cfg["company_value"])].copy()
    target = cfg["target_column"]
    stamp = cfg["timestamp_column"]
    data[target] = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    data[stamp] = pd.to_datetime(data[stamp], unit=cfg["timestamp_unit"], utc=True, errors="coerce")
    data = data.dropna(subset=[stamp, target]).sort_values(stamp)
    numeric = cfg["numeric_features"].copy()
    weather = cfg.get("weather")
    weather_quality = {}
    if weather:
        obs = pd.read_csv(ROOT / weather["path"])
        obs["observed_at"] = pd.to_datetime(obs[weather["time"]], unit=weather["unit"], utc=True)
        obs = obs.rename(columns={weather["station"]: weather["ride_location"]})
        fields = [weather["ride_location"], "observed_at"] + weather["features"]
        data = pd.merge_asof(data, obs[fields].sort_values("observed_at"), left_on=stamp,
                             right_on="observed_at", by=weather["ride_location"], direction="backward",
                             tolerance=pd.Timedelta(hours=weather["max_age_hours"]))
        weather_quality = {
            "matched_quotes": int(data["observed_at"].notna().sum()),
            "unmatched_quotes": int(data["observed_at"].isna().sum()),
            "duplicate_station_times": int(obs.duplicated([weather["ride_location"], "observed_at"]).sum()),
            "missing_inputs_after_join": data[weather["features"]].isna().sum().to_dict(),
        }
        numeric.extend(weather["features"])
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return data, numeric, weather_quality


def main():
    cfg = json.loads((ROOT / "config/dataset.json").read_text())
    data, numeric, weather_quality = load_quotes(cfg)
    target = cfg["target_column"]
    stamp = cfg["timestamp_column"]
    for column in cfg.get("nonnegative_features", []):
        data.loc[data[column] < 0, column] = np.nan
    features = numeric + cfg["categorical_features"]
    if set(features) & {target, stamp, *cfg["excluded_columns"]}:
        raise ValueError("Remove excluded, target or timestamp columns from the feature lists")
    times = data[stamp].dt.tz_convert(cfg.get("timezone", "UTC"))
    X = data[features].assign(hour=times.dt.hour, weekday=times.dt.weekday)
    y = data[target]
    groups = pd.factorize(times)[0]
    split = int((groups.max() + 1) * 0.8)
    train = groups < split
    if y[train].nunique() < 2:
        raise ValueError("Training requires a varying target")
    folds = [(np.flatnonzero(np.isin(groups[train], a)), np.flatnonzero(np.isin(groups[train], b)))
             for a, b in TimeSeriesSplit(n_splits=3).split(np.arange(split))]
    prep = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         numeric + ["hour", "weekday"]),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
         cfg["categorical_features"]),
    ])
    numeric_columns = numeric + ["hour", "weekday"]
    quadratic = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                              PolynomialFeatures(degree=2, include_bias=False))
    polynomial_prep = ColumnTransformer([
        ("numbers", quadratic, numeric_columns), prep.transformers[1],
    ])
    univariate = ColumnTransformer([("distance", make_pipeline(SimpleImputer(strategy="median"),
                                                                StandardScaler()), [numeric[0]])])
    baseline = DummyRegressor(strategy="constant", constant=cfg["normal_multiplier"])
    search = GridSearchCV(Pipeline([("prepare", prep), ("model", baseline)]), [
        {"model": [baseline]},
        {"model": [LinearRegression()], "prepare": [univariate]},
        {"model": [LinearRegression()]},
        {"model": [Ridge(alpha=1)], "prepare": [polynomial_prep]},
        {"model": [HistGradientBoostingRegressor(random_state=42, early_stopping=False)], "model__max_leaf_nodes": [7, 15]},
        {"model": [Ridge()], "model__alpha": [1, 10]},
        {"model": [DecisionTreeRegressor(random_state=42)], "model__max_depth": [4, 8, 12]},
    ], cv=folds, scoring="neg_root_mean_squared_error", error_score="raise")
    search.fit(X[train], y[train])
    pred = search.predict(X[~train])
    surge = y[~train] > cfg["normal_multiplier"]
    mse = mean_squared_error(y[~train], pred)
    result = dict(company=cfg["company_value"], train_rows=int(train.sum()), test_rows=int((~train).sum()),
                  test_start=str(times[~train].iloc[0]), model=str(search.best_params_),
                  candidates=[dict(parameters=str(p["model"]), preprocessing=("quadratic numeric" if p.get("prepare") is polynomial_prep else "one numeric feature" if p.get("prepare") is univariate else "full"), settings={k:v for k,v in p.items() if k.startswith("model__")}, cv_rmse=-s) for p, s in zip(
                      search.cv_results_["params"], search.cv_results_["mean_test_score"])],
                  mse=mse, rmse=np.sqrt(mse), r2=r2_score(y[~train], pred),
                  surge_test_rows=int(surge.sum()), surge_rmse=np.sqrt(mean_squared_error(
                      y[~train][surge], pred[surge])) if surge.any() else None)
    actual = y[~train]
    baseline_mse = mean_squared_error(actual, np.full(len(actual), cfg["normal_multiplier"]))
    result.update(weather_quality=weather_quality, baseline_test_mse=baseline_mse,
                  baseline_test_rmse=np.sqrt(baseline_mse),
                  by_multiplier=[{"actual": level, "count": int((actual == level).sum()),
                                  "rmse": np.sqrt(mean_squared_error(actual[actual == level], pred[actual == level]))}
                                 for level in sorted(actual.unique())])
    joblib.dump({"pipeline": search.best_estimator_, "config": cfg,
                 "choices": {c: sorted(X.loc[train, c].dropna().unique().tolist()) for c in cfg["categorical_features"]},
                 "defaults": X.loc[train, numeric].median().to_dict()}, ROOT / "reports/model.joblib")
    (ROOT / "reports/evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

