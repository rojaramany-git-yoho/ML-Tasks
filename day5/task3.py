import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split ,cross_val_score,RandomizedSearchCV,cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score,f1_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt, joblib



df=pd.read_csv("IBM_data.csv")
target = 'Attrition'

def add_cols(t):
    t["income_per_age"] = t["MonthlyIncome"] / (t["Age"] + 1)
    t["tenure_months"] = t["YearsAtCompany"] * 12
    t["happy_score"] = t["JobSatisfaction"] + t["WorkLifeBalance"]
    t["prior_years"] = t["TotalWorkingYears"] - t["YearsAtCompany"]
    return t
df =add_cols(df)

X = df.drop(columns=[target])
y = df[target]

# Hold out 20% immediately; do not touch X_test / y_test until final evaluation

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = X_train.select_dtypes("number").columns
cat_cols = X_train.select_dtypes(exclude="number").columns


num_pipe = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
)

cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"),
)

prep = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

# 3. Baseline LogisticRegression and RandomForest with 5-fold CV + results table

y_num = (y_train == "Yes").astype(int)

lr_pipe = make_pipeline(prep, LogisticRegression(max_iter=1000, class_weight="balanced"))
rf_pipe = make_pipeline(prep, RandomForestClassifier(random_state=42, class_weight="balanced"))

# ---------------------Task 3 above code took from task2 for continuity
# Add an XGBClassifier pipeline and handle imbalance with scale_pos_weight or class
# weights
spw=(y_num ==0).sum()/(y_num ==1).sum()

xgb_pipe= make_pipeline(
    prep,XGBClassifier(scale_pos_weight=spw,random_state= 42)
    )
# find the top 2 model for tuning
for name, pipe in [("lr", lr_pipe), ("rf", rf_pipe), ("xgb", xgb_pipe)]:
    score = cross_val_score(pipe, X_train, y_num , cv=5, scoring="roc_auc").mean()
    print(name, round(score, 3))

# Tune the best 2 models with RandomizedSearchCV and scoring='roc_auc'

lr_tune= RandomizedSearchCV(lr_pipe, {"logisticregression__alpha": [10, 1, 0.1]},
    n_iter=3,
    cv=5,
    scoring="roc_auc",
    random_state=42,
)
lr_tune.fit(X_train, y_num)

xgb_tune = RandomizedSearchCV(
    xgb_pipe,   
    {"xgbclassifier__max_depth": [3, 5]},
    n_iter=2,
    cv=5,
    scoring="roc_auc",
    random_state=42,
)
xgb_tune.fit(X_train, y_num)

# Comparing all 3 models (tuned LR, baseline RF, tuned XGB)

models = {
    "LR_tuned": lr_tune.best_estimator_,
    "RF": rf_pipe.fit(X_train, y_num),
    "XGB_tuned": xgb_tune.best_estimator_,
}

y_test_num = (y_test == "Yes").astype(int)
rows = []

# ROC-AUC and F1
for name, m in models.items():

    probs = m.predict_proba(X_test)[:, 1]
    preds = m.predict(X_test)
    rows.append({
        "Model": name,
        "ROC-AUC": round(float(roc_auc_score(y_test_num, probs)), 4),
        "F1": round(float(f1_score(y_test_num, preds)), 4),
    })
    fpr, tpr, _ = roc_curve(y_test_num, probs)
    plt.plot(fpr, tpr, label=name)

print(pd.DataFrame(rows).to_string(index=False))
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# Choose a threshold using the business cost (for example catching 75% of churners)
best_model = lr_tune.best_estimator_
oof_probs = cross_val_predict(best_model, X_train, y_num, cv=5, method="predict_proba")[:, 1]

fpr_tr, tpr_tr, ths = roc_curve(y_num, oof_probs)
threshold = float(ths[tpr_tr >= 0.75][0])
print("Chosen threshold (75% recall on train):", round(threshold, 3))

# Visualise feature importances of the best model and explain the top 5 in business terms

prep_step, model_step = best_model
names = prep_step.get_feature_names_out()

importance = np.abs(model_step.coef_[0])

top10 = pd.Series(importance, index=names).nlargest(10)

top10.sort_values().plot(kind="barh")
plt.title("Top 10 Important Features")
plt.tight_layout()
plt.show()

print(top10.head(5).round(4))


# Business Explanation of Your Actual Top 5 Features

# 1. cat__OverTime_No (0.6930): Employees who don't work overtime have a much lower exit risk, showing 
#   that predictable hours help retain staff.
# 2. cat__OverTime_Yes (0.6896): Regular overtime is the strongest driver pushing employees to
#    quit, making workload balancing and overtime caps the top retention lever.
# 3. cat__JobRole_Laboratory Technician (0.6547): Laboratory Technicians show elevated turnover 
#       compared with other roles, pointing to a need for role-specific 
#       pay reviews, lab shift relief, or clearer promotion paths.
# 4. cat__BusinessTravel_Non-Travel (0.5981): Employees who rarely or never travel for work stay longer, 
#       reflecting lower schedule disruption and fatigue.
# 5. cat__BusinessTravel_Travel_Frequently (0.5892): Frequent business travel raises attrition risk, so 
#       rotating travel duties or offering extra recovery days can cut exits in travel-heavy teams.

# --------------task4:-------------------------------------------------------
# Evaluate the chosen model once on the held-out test set and report ROC-AUC, F1 and the
# confusion matrix

test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= threshold).astype(int)

print("Final Test ROC-AUC:", round(float(roc_auc_score(y_test_num, test_probs)), 4))
print("Final Test F1:", round(float(f1_score(y_test_num, test_preds)), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test_num, test_preds))

# saving with joblib
joblib.dump(best_model,'model.joblib')
model=joblib.load('model.joblib')

X_test.head(5).to_csv("new_customers.csv", index=False)
new_df=pd.read_csv("new_customers.csv")
new_df=add_cols(new_df)

probs=model.predict_proba(new_df)[:,1]
pred = (probs>=0.5).astype(int)
out = new_df.assign(prob_leave =probs, predicted_leave = pred)
out.to_csv('predictions.csv')
print("Saved predictions.csv:", len(out), "rows")


