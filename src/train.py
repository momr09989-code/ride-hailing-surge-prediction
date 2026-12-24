"""Compare regressors on chronological folds, then evaluate the selected pipeline."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import LinearSVR, SVR
from sklearn.base import clone
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, make_scorer
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, RobustScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]


if __package__:
    from .features import time_features, bounded_prediction
    from .dataset import load_quotes, partitions
else:
    from features import time_features, bounded_prediction
    from dataset import load_quotes, partitions


def bounded_rmse(y, prediction, floor):
    return root_mean_squared_error(y, np.maximum(floor, prediction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/dataset.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    data, numeric, weather_quality = load_quotes(cfg)
    target = cfg["target_column"]
    stamp = cfg["timestamp_column"]
    if not numeric:
        raise ValueError("At least one numeric feature is needed for simple regression")
    features = numeric + cfg["categorical_features"]
    if set(features) & {target, stamp, "hour", "weekday", "source_period", *cfg["excluded_columns"], *cfg.get("identifier_columns", ["id"])}:
        raise ValueError("Remove excluded, target or timestamp columns from the feature lists")
    times = data[stamp].dt.tz_convert(cfg.get("timezone", "UTC"))
    X = data[features].assign(hour=times.dt.hour, weekday=times.dt.weekday)
    X = time_features(X)
    numeric_columns = list(X.columns.difference([*cfg["categorical_features"], "source_period"]))
    y = data[target]
    train, test, folds = partitions(times, cfg)
    if y[train].nunique() < 2:
        raise ValueError("Training requires a varying target")
    empty = [key for key in features if data.loc[train, key].isna().all()]
    if empty:
        raise ValueError(f"No valid training values for {empty}. Check the data and weather timestamps.")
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
        ("Polynomial regression", poly, LinearRegression(), {}),
        ("SGD regression", prep, SGDRegressor(random_state=42, average=True,
                                             max_iter=1500, tol=1e-5), {"alpha": [0.0001, 0.001]}),
        ("RBF SVR", prep, SVR(kernel="rbf", epsilon=0.1), {"C": [0.1, 1.0]}),
        ("Bagging", prep, BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=30), n_estimators=20,
            random_state=42, n_jobs=2), {"estimator__max_depth": [5, 9]}),
        ("Ridge", prep, Ridge(), {"alpha": [0.1, 1, 10, 100]}),
        ("Polynomial Ridge", poly, Ridge(), {"alpha": [1, 100, 1000]}),
        ("Decision tree", prep, DecisionTreeRegressor(random_state=42), {"max_depth": [3, 4, 8, 12], "min_samples_leaf": [10, 60]}),
        ("Linear SVR", prep, LinearSVR(dual=False, loss="squared_epsilon_insensitive",
                                      random_state=42), {"C": [0.1, 1, 10]}),
        ("Neural network", prep, MLPRegressor(hidden_layer_sizes=(24,), random_state=42,
                                             batch_size=min(512, len(folds[0][0])), max_iter=80 if train.sum() > 5000 else 500), {"alpha": [0.01]}),
        ("Random forest", prep, RandomForestRegressor(n_estimators=36, min_samples_leaf=30,
                                                       n_jobs=4, random_state=42), {"max_depth": [6, 12]}),
    ]
    if "source_period" in X:
        interaction = ColumnTransformer([prep.transformers[0], (
            "categories", prep.transformers[1][1], [*cfg["categorical_features"], "source_period"])])
        experiments.append(("Area-time Ridge", interaction, Ridge(), {"alpha": [10, 100]}))
    # Unlike linear regression, a tree needs a direct split on every category.
    full = ColumnTransformer([prep.transformers[0], ("categories", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cfg["categorical_features"])])
    experiments.append(("Full boosting", full, HistGradientBoostingRegressor(
        random_state=42, early_stopping=False),
        {"max_leaf_nodes": [4, 7, 15], "learning_rate": [0.04, 0.1]}))
    for label in ["Boosting", "Weighted boosting"]:
        experiments.append((label, prep, HistGradientBoostingRegressor(
            random_state=42, early_stopping=False), {"max_leaf_nodes": [4, 7, 15]}))

    fitted = {}
    candidates = []
    for label, transformer, estimator, grid in experiments:
        print(label, flush=True)
        pipeline = Pipeline([("prepare", transformer), ("model", estimator)])
        params = {"model__" + key: values for key, values in grid.items()}
        # Limit kernel fitting cost while scoring every validation and test row.
        cv_folds = folds
        fit_rows = np.arange(train.sum())
        if label == "RBF SVR":
            rng = np.random.default_rng(42)

            def sample(rows):
                return np.sort(rng.choice(rows, 8000, replace=False)) if len(rows) > 8000 else rows

            cv_folds = [(sample(a), v) for a, v in folds]
            fit_rows = sample(fit_rows)
        search = GridSearchCV(pipeline, params, cv=cv_folds, scoring=scoring,
                              error_score="raise", refit=False)
        kwargs = {}
        if label == "Weighted boosting":
            kwargs["model__sample_weight"] = np.where(y[train] > floor, 3.0, 1.0)
        search.fit(X[train], y[train], **kwargs)
        fitted[label] = clone(pipeline).set_params(**search.best_params_).fit(
            X[train].iloc[fit_rows], y[train].iloc[fit_rows], **kwargs)
        cv = search.cv_results_
        for i, setting in enumerate(cv["params"]):
            candidates.append(dict(model=label, settings=setting, cv_rmse=-cv["mean_test_score"][i],
                                   fit_rows=len(fit_rows), fold_fit_rows=[len(a) for a, _ in cv_folds],
                                   cv_std=cv["std_test_score"][i],
                                   fold_rmse=[-cv[f"split{j}_test_score"][i] for j in range(len(folds))]))

    winner = min(candidates, key=lambda item: item["cv_rmse"])
    actual = y[test]
    surge = actual > floor
    false_threshold = floor * 1.1
    scores = []
    for label, model in fitted.items():
        prediction = bounded_prediction(model, X[test], floor)
        best = min((c for c in candidates if c["model"] == label), key=lambda c: c["cv_rmse"])
        scores.append(dict(**best, mse=mean_squared_error(actual, prediction),
                           rmse=root_mean_squared_error(actual, prediction),
                           r2=r2_score(actual, prediction) if actual.nunique() > 1 else None,
                           mae=mean_absolute_error(actual, prediction),
                           surge_mae=mean_absolute_error(actual[surge], prediction[surge]) if surge.any() else None,
                           base_rmse=root_mean_squared_error(actual[~surge], prediction[~surge]) if (~surge).any() else None,
                           false_surge_rate=float((prediction[~surge] > false_threshold).mean()) if (~surge).any() else None,
                           surge_rmse=root_mean_squared_error(actual[surge], prediction[surge])
                           if surge.any() else None))
        if label == winner["model"]:
            pred = prediction
    result = next(row.copy() for row in scores if row["model"] == winner["model"])
    def window(index):
        stamps = times.iloc[index]
        return dict(start=str(stamps.min()), end=str(stamps.max()), rows=len(stamps),
                    surge_rate=float(y.iloc[index].gt(floor).mean()))

    train_ix = np.flatnonzero(train)
    base = next(item for item in scores if item["model"] == "Constant")
    result.update(configuration=cfg, cleaning=data.attrs["cleaning"], gap_hours=cfg.get("gap_hours", 0),
                  gap_rows=int((~(train | test)).sum()), false_surge_threshold=false_threshold,
                  training=window(train_ix), test=window(np.flatnonzero(test)),
                  folds=[dict(train=window(train_ix[a]), validation=window(train_ix[v])) for a,v in folds],
                  company=cfg["company_value"], train_rows=int(train.sum()), test_rows=len(actual),
                  test_start=str(times[test].iloc[0]), surge_test_rows=int(surge.sum()),
                  weather_quality=weather_quality, candidates=candidates, comparison=scores,
                  baseline_test_rmse=base["rmse"], baseline_test_mse=base["mse"],
                  by_multiplier=[dict(actual=float(level), count=int((actual == level).sum()),
                                      rmse=root_mean_squared_error(actual[actual == level], pred[actual == level]))
                                 for level in sorted(actual.unique())])
    bundle = {"pipeline": fitted[winner["model"]], "config": cfg, "cyclic": True,
              "choices": {c: sorted(X.loc[train, c].dropna().unique().tolist()) for c in cfg["categorical_features"]},
              "ranges": {k: [float(X.loc[train,k].min()), float(X.loc[train,k].max())] for k in numeric},
              "levels": sorted(y[train].unique().tolist()),
              "defaults": X.loc[train, numeric].median().to_dict()}
    reports = args.output
    reports.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, reports / "model.joblib", compress=3)
    (reports / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=4, user_api="openmp"):
        main()
