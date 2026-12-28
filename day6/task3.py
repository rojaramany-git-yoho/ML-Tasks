import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.metrics import silhouette_score, classification_report,confusion_matrix,RocCurveDisplay,precision_recall_curve,r2_score,root_mean_squared_error,mean_absolute_error
df = pd.read_csv('Telco-Customer-Churn.csv')
df = df.drop(columns=['customerID'])
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# --- Part A: Classification on Churn (0 / 1) ---
X = df.drop(columns=['Churn'])
y = df['Churn'].map({'No': 0, 'Yes': 1})

Xtemp, Xtest, ytemp, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
Xtrain, Xval, ytrain, yval = train_test_split(
    Xtemp, ytemp, test_size=0.25, random_state=42, stratify=ytemp
)

num_cols = Xtrain.select_dtypes(include='number').columns
cat_cols = Xtrain.select_dtypes(exclude='number').columns

numstep=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
catstep=OneHotEncoder(handle_unknown='ignore')

prep = ColumnTransformer([
    ('num', numstep, num_cols),
    ('cat', catstep, cat_cols),
])

# 1. LogisticRegression
lr_pipe = make_pipeline(prep, LogisticRegression(max_iter=5000))
lr_pipe.fit(Xtrain, ytrain)
print("LogisticRegression val acc:", round(lr_pipe.score(Xval, yval), 4))

# 2. DecisionTreeClassifier
dt_pipe = make_pipeline(prep, DecisionTreeClassifier(max_depth=5, random_state=42))
dt_pipe.fit(Xtrain, ytrain)
print("DecisionTree val acc:      ", round(dt_pipe.score(Xval, yval), 4))

# 3. RandomForestClassifier with OOB score
rf_pipe = make_pipeline(
    prep,
    RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    ),
)
rf_pipe.fit(Xtrain, ytrain)
oob = rf_pipe.named_steps['randomforestclassifier'].oob_score_
print("RandomForest OOB score:    ", round(oob, 4))
print("RandomForest val acc:      ", round(rf_pipe.score(Xval, yval), 4))

# 4. XGBClassifier with early stopping on validation set
Xval_prep = prep.fit(Xtrain, ytrain).transform(Xval)
xgb_pipe = make_pipeline(
    prep,
    XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        eval_metric='logloss',
        early_stopping_rounds=20,
        random_state=42,
    ),
)
xgb_pipe.fit(
    Xtrain,
    ytrain,
    xgbclassifier__eval_set=[(Xval_prep, yval)],
    xgbclassifier__verbose=False,
)
print("XGB best iteration:        ", xgb_pipe[-1].best_iteration)
print("XGB val acc:               ", round(xgb_pipe.score(Xval, yval), 4))

# Print predict_proba for 5 rows from LogisticRegression and compare with predict
sample = Xval.head(5)
probs = lr_pipe.predict_proba(sample)
preds = lr_pipe.predict(sample)
compare = pd.DataFrame({
    'prob_0_no_churn': probs[:, 0].round(4),
    'prob_1_churn': probs[:, 1].round(4),
    'predict': preds,
})
print(compare)

# --- Part B: Regression on MonthlyCharges (raw numeric, no .map(), no stratify) ---
X_reg = df.drop(columns=['MonthlyCharges'])
y_reg = df['MonthlyCharges']

Xr_temp, Xr_test, yr_temp, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)
Xr_train, Xr_val, yr_train, yr_val = train_test_split(
    Xr_temp, yr_temp, test_size=0.25, random_state=42
)

reg_num = Xr_train.select_dtypes(include='number').columns
reg_cat = Xr_train.select_dtypes(exclude='number').columns

prep_reg = ColumnTransformer([
    ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), reg_num),
    ('cat', OneHotEncoder(handle_unknown='ignore'), reg_cat),
])

lnr_pipe = make_pipeline(prep_reg, LinearRegression()).fit(Xr_train, yr_train)
# print("LinearRegression:", lnr_pipe[-1].coef_.round(3))

rd_pipe = make_pipeline(prep_reg, Ridge(alpha=1.0)).fit(Xr_train, yr_train)
# print("Ridge:           ", rd_pipe[-1].coef_.round(3))

las_pipe = make_pipeline(prep_reg, Lasso(alpha=0.1, max_iter=10000)).fit(Xr_train, yr_train)
# print("Lasso:           ", las_pipe[-1].coef_.round(3))

print("Zero lasso coefficients:", (las_pipe[-1].coef_ == 0).sum())

preds_df = pd.DataFrame({
    'Actual_MonthlyCharges': yr_val.values[:5],
    'LinearRegression': lnr_pipe.predict(Xr_val)[:5].round(2),
    'Ridge': rd_pipe.predict(Xr_val)[:5].round(2),
    'Lasso': las_pipe.predict(Xr_val)[:5].round(2),
})
print(preds_df)

# Run K-Means for k = 2 to 8 on two or three numeric columns, plot the elbow curve, calculate
# silhouette scores and describe the segments

cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
X_km = numstep.fit_transform(Xtrain[cols])

inertia = []
scores = []
ks = range(2, 9)
for k in ks:
   km = KMeans(k,random_state=7).fit(X_km)
   inertia.append(km.inertia_)
   scores.append(silhouette_score(X_km,km.labels_))
  
plt.plot(ks,inertia,marker="o",label ="Score")
plt.xlabel("k")
plt.ylabel("score")
plt.title("Elbow Curve",color = "Red")
plt.legend()
plt.show()

for k, sil in zip(ks, scores):
    print("k=",k, "|", "silhouette=",round(sil,3))
# --------------task4-----------

# For every classifier print accuracy, precision, recall, F1 and the confusion matrix; explain why
# accuracy misleads if the classes are imbalanced

ypred_lr  = lr_pipe.predict(Xval)
ypred_rf = rf_pipe.predict(Xval)
ypred_dt = dt_pipe.predict(Xval)
ypred_xgb = xgb_pipe.predict(Xval)

print("\n=== LogisticRegression ===")
print(classification_report(yval, ypred_lr))
print("Confusion Matrix:\n", confusion_matrix(yval, ypred_lr))

print("\n=== RandomForest ===")
print(classification_report(yval, ypred_rf))
print("Confusion Matrix:\n", confusion_matrix(yval, ypred_rf))

print("\n=== DecisionTree ===")
print(classification_report(yval, ypred_dt))
print("Confusion Matrix:\n", confusion_matrix(yval, ypred_dt))

print("\n=== XGBoost ===")
print(classification_report(yval, ypred_xgb))
print("Confusion Matrix:\n", confusion_matrix(yval, ypred_xgb))


# Why accuracy misleads when classes are imbalanced:
# In Telco Churn, ~73% of customers stay (class 0) and ~27% churn (class 1).
# A dummy model that predicts 0 for every row still scores ~0.73 accuracy
# while catching zero churners (recall = 0.00, F1 = 0.00 on class 1).
# Precision, recall, F1 on class 1, and the confusion matrix show whether
# the model actually catches churners (TP) or hides misses inside FN.

# Plot the ROC curves of 3 models in one chart with AUC


ax = plt.gca()
RocCurveDisplay.from_estimator(lr_pipe, Xval, yval, ax=ax, name='LR')
RocCurveDisplay.from_estimator(rf_pipe, Xval, yval, ax=ax, name='RF')
RocCurveDisplay.from_estimator(xgb_pipe, Xval, yval, ax=ax, name='XGB')
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.show()

# Choose a decision threshold that gives at least 75% recall and report the precision at that
# threshold
p = lr_pipe.predict_proba(Xval)[:, 1]
prec, rec, thresh = precision_recall_curve(yval, p)

best_th = 0
best_prec = 0

for pr, rc, th in zip(prec, rec, thresh):
    if rc >= 0.75 and pr > best_prec:
        best_prec = pr
        best_th = th

print("Threshold:", round(best_th, 3))
print("Precision:", round(best_prec, 3))


# Use GridSearchCV on the random forest (3 parameters) and RandomizedSearchCV on
# XGBoost (n_iter=15); print best parameters and scores

grid_rf = {
    "randomforestclassifier__n_estimators": (100, 200),
    "randomforestclassifier__max_depth": (5, 10, None),
    "randomforestclassifier__min_samples_leaf": (1, 3),
}
grid_search = GridSearchCV(
    make_pipeline(prep, RandomForestClassifier(random_state=42)),
    grid_rf,
    cv=5,
).fit(Xtrain, ytrain)
print("Grid Best settings:", grid_search.best_params_)
print("Grid Best Score:", round(grid_search.best_score_, 3))

grid_xgb = {
    "xgbclassifier__n_estimators": (100, 200, 300),
    "xgbclassifier__max_depth": (3, 5, 7),
    "xgbclassifier__learning_rate": (0.03, 0.05, 0.1),
}
rand_search = RandomizedSearchCV(
    make_pipeline(prep, XGBClassifier(eval_metric="logloss", random_state=42)),
    grid_xgb,
    n_iter=15,
    cv=5,
    random_state=42,
).fit(Xtrain, ytrain)
print("Rand Best settings:", rand_search.best_params_)
print("Rand Best Score:", round(rand_search.best_score_, 3))


# Report MAE, RMSE and R-squared for the regression model against a mean baseline; finally
# evaluate the single best model once on the test set

base = DummyRegressor(strategy="mean").fit(Xr_train, yr_train)
bp = base.predict(Xr_val)
rp = rd_pipe.predict(Xr_val)

print("Mean  -> MAE:", round(mean_absolute_error(yr_val, bp), 2), "RMSE:", round(root_mean_squared_error(yr_val, bp), 2), "R2:", round(r2_score(yr_val, bp), 3))
print("Ridge -> MAE:", round(mean_absolute_error(yr_val, rp), 2), "RMSE:", round(root_mean_squared_error(yr_val, rp), 2), "R2:", round(r2_score(yr_val, rp), 3))

best = rand_search.best_estimator_
print("Final Test Acc:", round(best.score(Xtest, ytest), 3))
print(classification_report(ytest, best.predict(Xtest)))