# Telco Customer Churn — End-to-End ML Workflow

## Overview
Two scripts implement the full modeling workflow on `Telco-Customer-Churn.csv`:
- **Script 1 (`source 1`):** Data inspection, data-leakage demonstration, feature engineering, ordered/one-hot encoders, overfitting diagnostics, 5-fold cross-validation, and `joblib` model persistence for inference on new customer rows.
- **Script 2 (`source 2`):** Multi-model classification (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `XGBClassifier`), regression on `MonthlyCharges`, `KMeans` segmentation, classification diagnostics (precision/recall/F1, confusion matrices, ROC/AUC, threshold selection), hyperparameter search, baseline comparison, and final held-out test evaluation.

## Data Preparation & Splitting
- Drops `customerID` before modeling and coerces `TotalCharges` with `pd.to_numeric(..., errors='coerce')` so blank string entries become `NaN`.
- Checks missing values, column data types, and remaining single-space strings (`df.isna().sum()`, `df.dtypes`, `df.eq(' ').sum()`).
- Uses two stratified `train_test_split` calls (`test_size=0.2`, then `test_size=0.25`, `random_state=42`) to produce a 60/20/20 `Xtrain` / `Xval` / `Xtest` split for `Churn` while keeping `Xtest` and `ytest` aside until final evaluation.
- Script 2 maps `Churn` to binary `{'No': 0, 'Yes': 1}` for classifiers and creates a separate unstratified 60/20/20 split (`Xr_train`, `Xr_val`, `Xr_test`) for continuous `MonthlyCharges` regression.

## Leak-Free Preprocessing & Feature Engineering
- Demonstrates why imputing and scaling on full `X` prior to splitting leaks validation and test distribution statistics (median, mean, standard deviation) into training.
- Wraps `SimpleImputer(strategy='median')` + `StandardScaler()` for numeric columns and `OneHotEncoder` (with `handle_unknown='ignore'` in Script 2) for categorical columns inside `ColumnTransformer` and `make_pipeline` so statistics are fit on training splits only.
- Script 1 adds engineered interaction features via `add_col(t)` (`avg_monthly_from_total = TotalCharges / (tenure + 1)` and `charge_diff = MonthlyCharges - avg_monthly_from_total`), log-transforms `TotalCharges` with `np.log1p`, and defines an explicit `OrdinalEncoder` for `Contract` (`['Month-to-month', 'One year', 'Two year']`, `unknown_value=-1`).

## Script 1: Diagnostics, Cross-Validation & Inference
- Classifies four reference problems: spam detection (supervised), customer segmentation (unsupervised), house price prediction (supervised), and anomaly detection (unsupervised).
- Evaluates `DecisionTreeClassifier` across `max_depth` values `[1, 3, 5, 10, None]` (`random_state=42`) and plots train vs. validation accuracy with a dashed vertical line at `"5"` marking where overfitting begins.
- Runs 5-fold `cross_val_score` on `make_pipeline(prep, LogisticRegression(max_iter=5000))` over `Xtrain`, `ytrain` and reports fold accuracies, mean, and standard deviation.
- Fits the pipeline on `Xtrain`, `ytrain`, saves and reloads it via `joblib.dump` / `joblib.load` (`model.joblib`), exports 3 rows to `new_customers.csv`, applies `add_col`, and scores churn probabilities with `predict_proba(...)[:, 1]`.

## Script 2: Model Comparison, Unsupervised Clustering & Tuning
- Compares four classifiers on `Xval`, `yval`: `LogisticRegression(max_iter=5000)`, `DecisionTreeClassifier(max_depth=5, random_state=42)`, `RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42, n_jobs=-1)` (reporting out-of-bag score), and `XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4, eval_metric='logloss', early_stopping_rounds=20, random_state=42)` using `Xtrain`-fitted validation features for early stopping.
- Compares `predict_proba` and `predict` on 5 validation rows from `LogisticRegression`.
- Trains `LinearRegression`, `Ridge(alpha=1.0)`, and `Lasso(alpha=0.1, max_iter=10000)` on `MonthlyCharges`, counts exact zero Lasso coefficients, and compares predictions on 5 validation rows.
- Runs `KMeans` (`random_state=7`) for `k = 2..8` on standardized `['tenure', 'MonthlyCharges', 'TotalCharges']`, plots the inertia elbow curve, and prints silhouette scores.
- Prints `classification_report` and `confusion_matrix` for every classifier, noting why accuracy misleads under the ~73/27 class imbalance (predicting `0` for all rows achieves ~0.73 accuracy with `0.00` churn recall and F1).
- Plots validation ROC curves with AUC for `LogisticRegression`, `RandomForest`, and `XGBoost` on one chart via `RocCurveDisplay.from_estimator`, and selects a probability threshold on `precision_recall_curve` maximizing precision subject to `recall >= 0.75`.
- Tunes `RandomForestClassifier` across 3 hyperparameters (`n_estimators`, `max_depth`, `min_samples_leaf`) using 5-fold `GridSearchCV` and `XGBClassifier` (`n_estimators`, `max_depth`, `learning_rate`) using 5-fold `RandomizedSearchCV` (`n_iter=15`, `random_state=42`).
- Benchmarks `Ridge` against `DummyRegressor(strategy='mean')` on `Xr_val`, `yr_val` using MAE, RMSE, and R², then evaluates `rand_search.best_estimator_` once on the held-out `Xtest`, `ytest`.
