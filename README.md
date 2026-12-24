# Ride-hailing surge multiplier prediction

See the [submission review in Arabic](reports/submission-ar.md) for the six preprocessing checks, lecture references, model selection and test limitations. Run `python -m unittest discover -s tests -v` with both raw CSVs present to verify the saved results.

This implementation of the Uber Surge Multiplier Prediction course idea uses Lyft quotes from Boston. It estimates the multiplier displayed at request time. The source contains 385,663 Uber quotes with a constant target and 307,408 Lyft quotes with seven observed levels from 1× to 3×. Inform the TA of the Lyft dataset substitution.

## Team responsibilities

Select a name to open the member’s GitHub profile or a task to view its assigned issue.

| Team member | Assigned task | Key files |
| --- | --- | --- |
| [Omar Mohamed](https://github.com/momr09989-code) | [Dataset selection - source, size and data quality](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/3) | [dataset.json](config/dataset.json), [audit_data.py](src/audit_data.py), [data_audit.json](reports/data_audit.json) |
| [Abdelrahman](https://github.com/abdelrahmanmo1432007-collab) | [Data cleaning - missing values and duplicates](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/4) | [dataset.py](src/dataset.py), [audit_data.py](src/audit_data.py), [train.py](src/train.py) |
| [Abdullah Mohamed](https://github.com/Abdullahmohamed243) | [Data preprocessing - outliers, imbalance, encoding and scaling](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/1) | [audit_outliers.py](src/audit_outliers.py), [train.py](src/train.py), [outliers.csv](reports/outliers.csv) |
| [Omar Samir](https://github.com/os8042642-cpu) | [Model training - regression models](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/5) | [train.py](src/train.py), [dataset.py](src/dataset.py) |
| [Ali Ashraf](https://github.com/aallyy55) | [Model comparison and justified best-model choice](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/6) | [train.py](src/train.py), [evaluation.json](reports/evaluation.json), [discussion-ar.md](reports/discussion-ar.md) |
| [Nour El Din Saad Eissa](https://github.com/noursaad-spec) | [GridSearchCV and hyperparameter tuning](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/2) | [train.py](src/train.py), [dataset.py](src/dataset.py), [evaluation.json](reports/evaluation.json) |
| [Ammar Yasser](https://github.com/ammar12132005-collab) | [Model evaluation - MSE, RMSE and R²](https://github.com/momr09989-code/ride-hailing-surge-prediction/issues/7) | [evaluation.json](reports/evaluation.json), [test_submission.py](tests/test_submission.py), [discussion-ar.md](reports/discussion-ar.md) |

## Run on Windows

Use Python 3.13. Tk is needed only for classic mode. From the project directory run:

```powershell
python -m pip install -r requirements.txt
python src/app.py
```

Double-click **Run SurgeScope.cmd** after installation, or use the Python command above. The bilingual desktop window runs offline with no browser or server. Close the window to quit. Explore prediction, analytics, model comparisons and data quality. For the original Tk interface use `python src/app.py --classic`.

The GUI loads the included fitted model. Select the pickup, destination and service, enter local weekday, hour and distance, and adjust the weather. The dashboard starts with the regular fare example. The classic form uses training medians. The displayed result is a research estimate for Boston quotes collected in 2018.

Use **Regular fare** or **Expected surge** to fill the form and run an example. With the included model, the examples predict 1.000× and 1.306×, selected to illustrate the range of predictions on the holdout. Edit any field and run the prediction again to compare. Choose العربية or English from the language menu.

## Reproduce or change the training data

Download [Uber & Lyft Cab prices](https://www.kaggle.com/datasets/ravi72munde/uber-lyft-cab-prices). Extract cab_rides.csv and weather.csv into data/raw/. Then run:

```powershell
python src/audit_data.py
python src/train.py
python src/audit_outliers.py
python src/plot_analysis.py
python src/app.py
```

Edit config/dataset.json to select a new CSV, target, company, numeric and categorical fields, timezone and timestamp unit. Use a null company column for single-provider sources. Remove the weather block if the new source has no weather observations. Update nonnegative_features to match the new schema. Rerun the audit, training, outlier audit and chart generation to regenerate the model, report and form choices. Retain a copy of the prior configuration and results for version comparisons.

For a separate run, use the same UTF-8 config for all four commands. Paths inside it are relative to the project root or absolute. Provide at least one numeric field, a varying training target, a positive base, and enough distinct times for three folds. Set `gap_hours` to match the time density (zero disables the gap). The rate fields in summary.json are fractions. Chart names and optional weather inputs are handled independently.

```powershell
python -m src.audit_data --config config/dataset.json --output alternative/data_audit.json
python -m src.train --config config/dataset.json --output alternative
python -m src.audit_outliers --config config/dataset.json --output alternative
python -m src.plot_analysis --config config/dataset.json --output alternative
python -m src.app --reports alternative
```

Run `python -m unittest discover -s tests -v` for regression checks on the bundled Boston reports. Without optional reports, the desktop application can still predict. The fitted model is required. Only load trusted model files.

## Experiment and discussion

- The source has 693,071 quotes. Inspect reports/data_audit.json for duplicates, missing values and the per-provider target distribution. Reject missing timestamps and targets below the base or non-finite. Remove 21 Lyft duplicates matching on all fields except ID. With `deduplicate_by_features` enabled, count another 15 matches just once by timestamp, model inputs and target, retaining 307,372 rows. Price differences between these pairs are deliberately ignored because price is excluded from modeling. Convert invalid numeric inputs and nonpositive distances to missing. Impute numeric medians and common categories within each training fold. Preserve real high multipliers because predicting them is the objective.
- Join weather at pickup location using the latest available observation within three hours. Encode Boston-local hour and weekday as sine/cosine pairs. Supply, demand and traffic are unobserved in this dataset. Price is excluded because it incorporates the target. Encode categorical fields and scale numeric features within each fold.
- Reserve the newest 20% of distinct timestamps for evaluation. Exclude the last hour before each validation and test boundary from fitting. The final split has 244,503 training, 797 gap and 62,072 test rows. Every quote at the same timestamp stays in one partition. Three expanding time folds select the smallest mean validation RMSE with GridSearchCV.
- Compare the constant 1× baseline, simple and multiple linear regression, quadratic numerical features with Ridge, Ridge and a regression tree. Also evaluate a mean predictor, linear SVR, a neural network, random forest, Ridge with pickup/time interactions and histogram gradient boosting with and without triple weight on surge quotes. Apply a 1× floor during validation, testing and display.
- The 18 experiments include ordinary quadratic regression, averaged SGD regression, bagged trees and RBF SVR. For kernel training only, sample up to 8,000 rows without replacement within each training window and again for the final fit (seed 42). Every model uses the full validation and test windows. See fit_rows and fold_fit_rows in the report.
- Read reports/evaluation.json for all 46 settings, validation scores and dispersion, split windows, held-out MAE, MSE, RMSE, R² and errors by surge status. The full-encoding boosting variant keeps a separate indicator for each category. Missing metrics are displayed as a dash. RMSE measures error in multiplier units. R² measures how much variation the model explains. Surge-only RMSE shows how well it handles the rarer increases. The target is numeric, so the natural target distribution is preserved.
- For the individual discussion, demonstrate one prediction, trace it to the fitted pipeline, explain the time split and price leakage, and relate the errors on surge quotes to the overall results. Each member should be ready to demonstrate their own contribution and explain a limitation.

See [technical fixes](reports/technical-fixes-ar.md), [discussion and scores](reports/discussion-ar.md) and [five charts](reports/charts).

## Team handover

Each member should link their own commits or pull requests to their assigned issue and prepare to explain their work during the individual discussion.

Run `python src/audit_outliers.py` to reproduce the [outlier audit](reports/outliers-ar.md) and its [per-feature counts](reports/outliers.csv).
