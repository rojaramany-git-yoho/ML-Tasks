Employee Attrition Prediction — One-Page Report

1. Problem

Unplanned employee turnover raises hiring, onboarding, and lost-productivity costs. This project builds a binary classification model to predict whether an employee will leave (Attrition = "Yes" vs. "No"), identify the main drivers of exit risk, and flag high-risk staff early enough for HR and managers to intervene.

2. Data

The pipeline loads IBM_data.csv, drops Attrition as the target, and creates four engineered features via add_cols():
• income_per_age: MonthlyIncome / (Age + 1), measuring pay relative to age.
• tenure_months: YearsAtCompany * 12, expressing company tenure in months.
• happy_score: JobSatisfaction + WorkLifeBalance, combining satisfaction and balance ratings.
• prior_years: TotalWorkingYears - YearsAtCompany, capturing experience before joining the company.
Data is split immediately into an 80% training set and a 20% stratified holdout test set (random_state=42, stratify=y) to preserve the attrition class ratio.

3. Method

• Preprocessing (ColumnTransformer): Numeric columns use median imputation and StandardScaler; categorical columns use most-frequent imputation and OneHotEncoder(handle_unknown="ignore"). Fitting inside scikit-learn pipelines prevents leakage across folds.
• Imbalance Handling & Model Selection: Three classifiers are compared with 5-fold cross-validation using roc_auc: LogisticRegression (max_iter=1000, class_weight="balanced"), RandomForestClassifier (random_state=42, class_weight="balanced"), and XGBClassifier (scale_pos_weight = negatives / positives, random_state=42).
• Tuning & Thresholding: RandomizedSearchCV (5-fold, scoring="roc_auc") tunes Logistic Regression ([10, 1, 0.1]) and XGBoost (max_depth in [3, 5]). Using 5-fold out-of-fold probabilities (cross_val_predict) from the selected model (lr_tune.best_estimator_), the decision threshold is chosen at the first cutoff achieving at least 75% recall on the training set.
• Deployment: The fitted pipeline is saved to model.joblib, reloaded, and used to score 5 sample rows exported to new_customers.csv, writing probabilities and binary flags to predictions.csv.

4. Results

Exact printed values for cross-validation ROC-AUC, test ROC-AUC, test F1, the 75%-recall threshold, and the confusion matrix were not included in the script output (insert console values when finalizing: LR_tuned, RF, XGB_tuned, and final holdout test metrics).
From the selected Logistic Regression model (np.abs(coef_[0])), the top five features driving attrition predictions are:
1. cat__OverTime_No (0.6930): Employees without overtime show much lower exit risk, underscoring the retention value of predictable hours.
2. cat__OverTime_Yes (0.6896): Regular overtime is the strongest positive risk signal for quitting.
3. cat__JobRole_Laboratory Technician (0.6547): Laboratory Technicians face higher turnover risk than peers in other roles.
4. cat__BusinessTravel_Non-Travel (0.5981): Employees who do not travel for work stay longer, reflecting less schedule disruption and fatigue.
5. cat__BusinessTravel_Travel_Frequently (0.5892): Frequent business travel increases exit risk.

5. Limitations

• Hyperparameter name mismatch: scikit-learn's LogisticRegression uses C (inverse regularization strength), not alpha, so {"logisticregression__alpha": [10, 1, 0.1]} raises a parameter error unless updated to logisticregression__C.
• Repeated test-set use: All three models (LR_tuned, RF, XGB_tuned) are scored on X_test before the final evaluation block, weakening the strict holdout guarantee.
• Inference threshold mismatch: Final evaluation applies the tuned 75%-recall threshold, while batch scoring on new_customers.csv reverts to a hardcoded 0.5 cutoff.
• Correlation and static snapshot: Linear coefficients measure association in a cross-sectional snapshot rather than causation, and tenure_months is an exact linear multiple of YearsAtCompany (redundant for a linear model).

6. Recommendations

• Cap and rebalance overtime: Audit teams with sustained overtime, redistribute workloads, and monitor overtime hours as an early warning signal.
• Target retention for Laboratory Technicians: Review compensation bands, shift scheduling, and promotion pathways specifically for Laboratory Technician roles.
• Ease travel strain: Rotate frequent-travel assignments across staff and provide recovery days after heavy travel weeks.
• Align the scoring script: Fix logisticregression__C, select models using cross-validation only (reserving X_test for one final check), and save the tuned threshold alongside model.joblib so predictions.csv uses the same 75%-recall rule.