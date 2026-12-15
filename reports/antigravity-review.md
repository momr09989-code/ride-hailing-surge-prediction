> Historical review before retraining. See [current evaluation](evaluation.json).

# Independent Project Review & Recommendations

Scope inspected: `README.md`, `config/dataset.json`, `src/audit_data.py`, `src/train.py`, `reports/data_audit.json`, and `reports/evaluation.json`.

---

## 1. Data & Preparation

* **Extend the data audit to cover weather and join quality:** `src/audit_data.py` currently audits `cab_rides.csv` only, and `reports/data_audit.json` was generated from an older `config/dataset.json` (missing `weather`, `timezone`, and `nonnegative_features`). Extend `audit_data.py` to check `weather.csv` missingness, timestamp coverage overlap, duplicate `(location, time_stamp)` rows prior to `merge_asof`, and the percentage of rides left with unmatched (`NaN`) weather within `max_age_hours: 3`.
* **Deduplicate on domain keys rather than raw rows:** `src/train.py` runs `drop_duplicates()` before removing `id`. Because `id` is unique per row, logical duplicate requests (identical `time_stamp`, `source`, `destination`, `name`, `distance`, and `surge_multiplier`) are not caught. Check for and document domain-key duplicates after excluding `id`.
* **Check precipitation features and service-tier behavior:** `config/dataset.json` imports `temp`, `humidity`, `wind`, `clouds`, and `pressure`, omitting precipitation (`rain`, if present in `weather.csv`). Also inspect target behavior across `name` (e.g., whether shared-ride tiers structurally stay at `1.0`), as `name` interacts strongly with surge eligibility.
* **Encode cyclical time and spatiotemporal interactions:** `src/train.py` passes `hour` (`0–23`) and `weekday` (`0–6`) through `StandardScaler` as linear numbers, creating artificial jumps between `23` and `0` for linear models. Use cyclical `sin`/`cos` (or one-hot) encoding for `hour` and `weekday`, and test `source × hour` / peak-period interaction terms for linear regressors.
* **Guard target and distance edge cases:** `nonnegative_features` converts `< 0` distances to `NaN`, which is good; also audit `distance == 0`, extreme distance outliers, and any `surge_multiplier < 1.0`.

---

## 2. Time Validation

* **Add a purge/embargo gap at fold and test boundaries:** `src/train.py` keeps identical timestamps in the same split (`pd.factorize(times)`), preventing exact-timestamp leakage. However, surge multipliers at a given `source` persist over short windows (15–60+ minutes). With zero time gap between the end of a training fold and the start of validation/test, requests seconds apart leak live surge state. Add an embargo gap (e.g., 1–3 hours, matching `max_age_hours`) before each validation and test window.
* **Watch uneven time density when splitting by unique timestamp index:** Splitting at `80%` of unique timestamps (`groups < split`) and running `TimeSeriesSplit(n_splits=3)` over unique group indices can produce folds covering uneven wall-clock durations if data collection has multi-hour or multi-day gaps. Log `start_time`, `end_time`, row count, and surge rate (`y > 1.0`) for every CV fold and the held-out test set.
* **Keep preprocessing strictly inside CV pipelines:** Imputation, scaling, and one-hot encoding are already inside `ColumnTransformer` within `Pipeline`, which avoids distribution leakage—preserve this pattern when adding any feature engineering or target transformations.

---

## 3. Models

* **Reconcile course-required models vs. optional modern models:** Confirm the exact regression model list taught in the course (e.g., Linear, Polynomial, Ridge, Lasso/ElasticNet, KNN, SVR, Decision Tree, Random Forest) so every required family is benchmarked. Keep required course models clearly separated in reports from the optional newer model (`HistGradientBoostingRegressor`, already added in `src/train.py` line 71).
* **Address severe target skew and discrete surge tiers:** In `reports/data_audit.json`, `93.18%` of Lyft rows (`286,433 / 307,408`) are `1.0`, while surge takes 6 discrete values (`1.25` to `3.0`). Current `Ridge(alpha=10)` achieves only `R² = 0.0288` on test because additive linear features without spatiotemporal interactions default toward the global mean (`~1.04`).
  * Broaden regularization and tree searches (e.g., log-spaced `alpha` for Ridge/Lasso, `min_samples_leaf` and `max_depth` for trees/ensembles to prevent the depth-12 overfitting seen at `cv_rmse = 0.1402`).
  * Enforce the domain lower bound (`surge_multiplier >= 1.0`) by clipping predictions at `1.0` during evaluation/inference (or testing a `log(y - 1 + eps)` / hurdle formulation if permitted by course rules).
* **Evaluate every model family systematically:** Rather than reporting held-out test scores only for `search.best_estimator_`, fit the best-tuned configuration of each model family on the full training split and report a side-by-side comparison table across both CV and held-out test metrics.

---

## 4. Metrics

* **Report Held-Out Baseline Scores Alongside Candidate Models:** `reports/evaluation.json` lists CV RMSE for `DummyRegressor(1.0)` (`0.1377`), `Ridge`, and `DecisionTreeRegressor`, but only reports test metrics for the single winner (`rmse = 0.1366`, `surge_rmse = 0.4977`). Compute and save held-out test metrics for the `1.0` baseline and each model family so improvements on surge episodes are directly verifiable.
* **Supplement RMSE and R² with tail-aware diagnostics:** Because `93%` of records equal `1.0`, overall RMSE rewards conservative models that severely underpredict true surges (`surge_rmse = 0.4977` on the `4,335` surge test rows). Add:
  * **Overall MAE** and **Surge-only MAE / RMSE** (`y > 1.0`).
  * **Non-surge RMSE / false-surge rate** (`y == 1.0`, e.g., fraction predicted `> 1.10`) to verify a model does not improve surge error simply by overpredicting base rides.
  * **Per-multiplier-tier error** (`1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0`) to show where predictive power degrades.
  * **CV fold dispersion** (`std_test_score` alongside `mean_test_score`) to detect temporal instability across folds.

---

## 5. GUI

* **Fix the training-to-inference feature schema contract before building the UI:** `src/train.py` feeds 11 columns into `ColumnTransformer` (`distance`, 5 weather features, `hour`, `weekday`, `source`, `destination`, `name`), while `cfg["numeric_features"]` in `model.joblib` only lists `["distance"]` and `defaults` stores medians for `distance` plus weather (excluding `hour` and `weekday`). Extract a shared feature-construction function (e.g., `src/features.py`) used by both `train.py` and the GUI so single-row inference never fails with missing columns or timezone mismatches (`America/New_York`).
* **Design inputs around realistic request-time information:**
  * Populate dropdowns for `source`, `destination`, and `name` directly from `choices` in `model.joblib` (blocking `source == destination` if absent in training data).
  * Accept a ride request date/time (defaulting to current local Boston time or sample timestamps) and derive `hour` and `weekday` automatically.
  * Pre-fill weather sliders/inputs from `defaults` in `model.joblib` with quick scenario presets (e.g., Clear, Rain/High Humidity, Cold Night) so markers can test sensitivity without typing 5 meteorological values manually.
* **Clamp and contextualize outputs:** Clamp displayed multipliers to `>= 1.00x`, show both the raw numeric prediction and nearest Lyft surge tier (`1.0x, 1.25x, 1.5x, ...`), and display a brief disclaimer noting the model is trained on historical Lyft Boston data.

---

## 6. Team Handover

* **Regenerate stale reports and sync documentation:** `src/train.py` already includes `LinearRegression` and `HistGradientBoostingRegressor`, and `config/dataset.json` includes `weather` and `timezone`, yet `reports/data_audit.json`, `reports/evaluation.json`, and `README.md` (line 49) still reflect an earlier 3-model run without weather audit details. Re-run both scripts and commit matching code, config, and JSON reports together.
* **Close the two external course checkpoints early:** Before freezing experiments, get written TA confirmation on (1) using the Lyft cohort due to constant `1.0` Uber targets, and (2) the complete list of required course regression algorithms (`README.md` lines 32 and 42).
* **Modularize `src/train.py` for conflict-free GitHub collaboration:** Add `--config` and `--output` CLI flags to `src/train.py` (matching `src/audit_data.py`), and split data loading/feature engineering, model search specs, metric reporting, and the GUI into separate modules under `src/`. Assign clear ownership per module/PR while requiring every team member to review the leakage controls (excluded `price`/`id`, backward `merge_asof`, and chronological split with embargo) before submission.
