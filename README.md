# Ride-hailing surge multiplier prediction

This implementation of the Uber Surge Multiplier Prediction course idea uses Lyft quotes from Boston. It estimates the multiplier displayed at request time. The source contains 385,663 Uber quotes with a constant target and 307,408 Lyft quotes with seven observed levels from 1× to 3×. Inform the TA of the Lyft dataset substitution.

## Run on Windows

Use Python 3.13 with Tk. From the project directory run:

```powershell
python -m pip install -r requirements.txt
python src/app.py
```

The GUI loads the included fitted model. Select the pickup, destination and service, enter local weekday, hour and distance, and adjust the weather. Weather defaults use training medians. The displayed result is a research estimate for Boston quotes collected in 2018.

Use **Regular fare** or **Expected surge** to fill the form and run an example. With the included model, the examples predict 1.000× and 1.394×, selected to illustrate the range of predictions on the holdout. Edit any field and run the prediction again to compare. Choose العربية or English from the language menu.

## Reproduce or change the training data

Download [Uber & Lyft Cab prices](https://www.kaggle.com/datasets/ravi72munde/uber-lyft-cab-prices). Extract cab_rides.csv and weather.csv into data/raw/. Then run:

```powershell
python src/audit_data.py
python src/train.py
python src/audit_outliers.py
python src/plot_analysis.py
python src/app.py
```

Edit config/dataset.json to select a new CSV, target, company, numeric and categorical fields, timezone and timestamp unit. Use a null company column for single-provider sources. Remove the weather block if the new source has no weather observations. Update nonnegative_features to match the new schema. Rerun the audit and training to regenerate the model, report and form choices. Retain a copy of the prior configuration and results for version comparisons.

## Experiment and discussion

- The source has 693,071 quotes. Inspect reports/data_audit.json for duplicates, missing values and the per-provider target distribution. Remove 21 Lyft duplicates matching on all fields except ID (307,387 remain) and unusable timestamps or targets. Convert invalid numeric inputs and negative distances to missing. Impute numeric medians and common categories within each training fold. Preserve real high multipliers because predicting them is the objective.
- Join weather at pickup location using the latest available observation within three hours. Encode Boston-local hour and weekday as sine/cosine pairs. Supply, demand and traffic are unobserved in this dataset. Price is excluded because it incorporates the target. Encode categorical fields and scale numeric features within each fold.
- Use the oldest 80% of distinct timestamps for training and reserve the newest 20% for evaluation. Every quote at the same timestamp stays in one partition. Three expanding time folds select the smallest mean validation RMSE with GridSearchCV.
- Compare the constant 1× baseline, simple and multiple linear regression, quadratic numerical features with Ridge, Ridge and a regression tree. Also evaluate a mean predictor, linear SVR, a neural network, random forest and histogram gradient boosting with and without triple weight on surge quotes. Apply a 1× floor during validation, testing and display.
- Read reports/evaluation.json for each setting, validation RMSE, selected estimator and held-out MSE, RMSE and R². RMSE measures error in multiplier units. R² measures how much variation the model explains. Surge-only RMSE shows how well it handles the rarer increases. The target is numeric, so the natural target distribution is preserved.
- For the individual discussion, demonstrate one prediction, trace it to the fitted pipeline, explain the time split and price leakage, and relate the errors on surge quotes to the overall results. Each member should be ready to demonstrate their own contribution and explain a limitation.

See [discussion and scores](reports/discussion-ar.md) and [five charts](reports/charts).

## Team handover

Each member should choose a substantive change, implement it on their own branch, run the relevant checks, and open a pull request under their own account. Suitable work includes investigating weather coverage, comparing errors by service, testing a new CSV configuration, and improving input validation. Record actual contributions in the pull requests.

Run `python src/audit_outliers.py` to reproduce the [outlier audit](reports/outliers-ar.md) and its [per-feature counts](reports/outliers.csv).
