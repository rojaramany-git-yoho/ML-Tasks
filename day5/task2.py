import pandas as pd
from sklearn.model_selection import train_test_split ,cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


df=pd.read_csv("IBM_data.csv")
target = 'Attrition'

df["income_per_age"] = df["MonthlyIncome"] / (df["Age"] + 1)
df["tenure_months"] = df["YearsAtCompany"] * 12
df["happy_score"] = df["JobSatisfaction"] + df["WorkLifeBalance"]
df["prior_years"] = df["TotalWorkingYears"] - df["YearsAtCompany"]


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

lr_auc = cross_val_score(lr_pipe, X_train, y_num, cv=5, scoring="roc_auc").mean()
lr_f1 = cross_val_score(lr_pipe, X_train, y_num, cv=5, scoring="f1").mean()
rf_auc = cross_val_score(rf_pipe, X_train, y_num, cv=5, scoring="roc_auc").mean()
rf_f1 = cross_val_score(rf_pipe, X_train, y_num, cv=5, scoring="f1").mean()

results = pd.DataFrame({
    "Model": ["LR", "RF"],
    "ROC-AUC": [lr_auc, rf_auc],
    "F1": [lr_f1, rf_f1],
}).round(4)

print(results)