"""Compare regressors on chronological folds, then evaluate the selected pipeline."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, make_scorer
from threadpoolctl import threadpool_limits
if __package__:
    from .features import time_features, bounded_prediction
else:
    from features import time_features, bounded_prediction
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, RobustScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]


def load_quotes(cfg, *, audit=False):
    data = pd.read_csv(ROOT / cfg["path"]).drop_duplicates()
    if cfg["company_column"]:
        data = data.loc[data[cfg["company_column"]].eq(cfg["company_value"])].copy()
    target = cfg["target_column"]
    stamp = cfg["timestamp_column"]
    data[target] = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    data[stamp] = pd.to_datetime(data[stamp], unit=cfg["timestamp_unit"], utc=True, errors="coerce")
    data = data.dropna(subset=[stamp, target]).sort_values(stamp)
    keys = data.columns.difference(cfg.get("identifier_columns", ["id"]))
    data = data.drop_duplicates(subset=keys)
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
    if audit:
        return data, numeric, weather_quality
    for key in ("humidity", "clouds"):
        if key in numeric:
            data.loc[~data[key].between(0, 1), key] = np.nan
    if "wind" in numeric:
        data.loc[data.wind < 0, "wind"] = np.nan
    if "pressure" in numeric:
        data.loc[data.pressure <= 0, "pressure"] = np.nan
    return data, numeric, weather_quality


def bounded_rmse(y, prediction, floor):
    return root_mean_squared_error(y, np.maximum(floor, prediction))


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
    X = time_features(X)
    numeric_columns = list(X.columns.difference(cfg["categorical_features"]))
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
         numeric_columns),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
         cfg["categorical_features"]),
    ])
    simple = ColumnTransformer([("single", make_pipeline(SimpleImputer(strategy="median"),
                                                          StandardScaler()), [numeric[0]])])
    poly = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                                  PolynomialFeatures(2, include_bias=False)), numeric_columns),
        prep.transformers[1],
    ])
    floor = cfg["normal_multiplier"]
    scoring = make_scorer(bounded_rmse, greater_is_better=False, floor=floor)
    experiments = [
        ("Constant", prep, DummyRegressor(strategy="constant", constant=floor), {}),
        ("Mean", prep, DummyRegressor(strategy="mean"), {}),
        ("Simple linear", simple, LinearRegression(), {}),
        ("Multiple linear", prep, LinearRegression(), {}),
        ("Ridge", prep, Ridge(), {"alpha": [1, 10]}),
        ("Polynomial Ridge", poly, Ridge(), {"alpha": [1, 100]}),
        ("Decision tree", prep, DecisionTreeRegressor(random_state=42), {"max_depth": [4, 8, 12]}),
        ("Linear SVR", prep, LinearSVR(dual=False, loss="squared_epsilon_insensitive",
                                      random_state=42), {"C": [0.1, 1]}),
        ("Neural network", prep, MLPRegressor(hidden_layer_sizes=(24,), random_state=42,
                                             batch_size=512, max_iter=80), {"alpha": [0.01]}),
        ("Random forest", prep, RandomForestRegressor(n_estimators=36, min_samples_leaf=30,
                                                       n_jobs=4, random_state=42), {"max_depth": [6, 12]}),
    ]
    for label in ["Boosting", "Weighted boosting"]:
        experiments.append((label, prep, HistGradientBoostingRegressor(
            random_state=42, early_stopping=False), {"max_leaf_nodes": [7, 15]}))

    fitted = {}
    candidates = []
    for label, transformer, estimator, grid in experiments:
        print(label, flush=True)
        pipeline = Pipeline([("prepare", transformer), ("model", estimator)])
        params = {"model__" + key: values for key, values in grid.items()}
        search = GridSearchCV(pipeline, params, cv=folds, scoring=scoring, error_score="raise")
        kwargs = {}
        if label == "Weighted boosting":
            kwargs["model__sample_weight"] = np.where(y[train] > floor, 3.0, 1.0)
        search.fit(X[train], y[train], **kwargs)
        fitted[label] = search.best_estimator_
        for setting, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
            candidates.append(dict(model=label, settings=setting, cv_rmse=-score))

    winner = min(candidates, key=lambda item: item["cv_rmse"])
    actual = y[~train]
    surge = actual > floor
    scores = []
    for label, model in fitted.items():
        prediction = bounded_prediction(model, X[~train], floor)
        best = min((c for c in candidates if c["model"] == label), key=lambda c: c["cv_rmse"])
        scores.append(dict(**best, mse=mean_squared_error(actual, prediction),
                           rmse=root_mean_squared_error(actual, prediction),
                           r2=r2_score(actual, prediction),
                           surge_rmse=root_mean_squared_error(actual[surge], prediction[surge])
                           if surge.any() else None))
        if label == winner["model"]:
            pred = prediction
    result = next(row.copy() for row in scores if row["model"] == winner["model"])
    result.update(company=cfg["company_value"], train_rows=int(train.sum()), test_rows=len(actual),
                  test_start=str(times[~train].iloc[0]), surge_test_rows=int(surge.sum()),
                  weather_quality=weather_quality, candidates=candidates, comparison=scores,
                  baseline_test_rmse=scores[0]["rmse"], baseline_test_mse=scores[0]["mse"],
                  by_multiplier=[dict(actual=float(level), count=int((actual == level).sum()),
                                      rmse=root_mean_squared_error(actual[actual == level], pred[actual == level]))
                                 for level in sorted(actual.unique())])
    bundle = {"pipeline": fitted[winner["model"]], "config": cfg, "cyclic": True,
              "choices": {c: sorted(X.loc[train, c].dropna().unique().tolist()) for c in cfg["categorical_features"]},
              "defaults": X.loc[train, numeric].median().to_dict()}
    reports = ROOT / "reports"
    joblib.dump(bundle, reports / "model.joblib", compress=3)
    (reports / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        main()
