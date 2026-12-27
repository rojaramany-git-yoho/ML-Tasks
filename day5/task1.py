import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 

df=pd.read_csv("IBM_data.csv")
target = 'Attrition'

X = df.drop(columns=[target])
y = df[target]

# Hold out 20% immediately; do not touch X_test / y_test until final evaluation

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(df.shape)
print(df.dtypes)
print(df.isna().sum().sum())
print(df.duplicated().sum())

print("Count",df[target].value_counts(dropna=False))
print("Percentage:",df[target].value_counts(dropna=False, normalize=True).mul(100))



y_num = (y_train == "Yes").astype(int)
top5 = X_train.select_dtypes("number").corrwith(y_num).abs().sort_values(ascending=False).head(5)
print(top5.head(5).round(3))


# another way :
# df["Attrition_num"] = (df["Attrition"] == "Yes").astype(int)

# corr = (
#     df.corr(numeric_only=True)["Attrition_num"]
#     .drop("Attrition_num")
#     .abs()
#     .sort_values(ascending=False)
# )
# print(corr.head(10).round(3))

for col in top5.index:
  no_val=  X_train.loc[y_train =='No',col].dropna()
  yes_val= X_train.loc[y_train=='Yes',col].dropna()
  plt.boxplot([no_val,yes_val], tick_labels=['No','Yes'])
  plt.title(f"{col} vs {target}")
  plt.show()



# Assumptions:
# 1. Each row is an independent employee record collected before any exit (no post-exit leakage).
# 2. ID and constant columns (EmployeeNumber, EmployeeCount, Over18, StandardHours) carry no signal and will be dropped.
# 3. The class split (~83.88% No / ~16.12% Yes) reflects future data and is preserved with stratify=y.
# 4. All preprocessing and tuning fit on X_train only; the 20% X_test split is scored once at the end.
#
# Metric to optimise: F1 score on Attrition == "Yes"
# Why: Because only 16.12% of rows are "Yes", F1 balances catching actual leavers (recall)
# and avoiding false alarms (precision) at the decision cutoff. With 83.88% "No", ROC-AUC
# can look optimistic even when many false positives occur, so F1 is used as the primary metric
# (with ROC-AUC kept only as an optional ranking check).
