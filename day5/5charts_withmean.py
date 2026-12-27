import os
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("IBM_data.csv")
target = "Attrition"

print(df.shape)
print(df.dtypes)
print(df.isna().sum().sum())
print(df.duplicated().sum())

print("Count:\n", df[target].value_counts(dropna=False))
print(
    "Percentage:\n",
    df[target].value_counts(dropna=False, normalize=True).mul(100).round(2),
)

y_num = (df[target] == "Yes").astype(int)
corr = df.select_dtypes("number").corrwith(y_num).abs().sort_values(ascending=False)
print("\nTop 5 numeric correlations:\n", corr.head(5).round(3))

os.makedirs("reports/figures", exist_ok=True)

# 1. OverTime vs Attrition Rate (%)
overtime_rate = y_num.groupby(df["OverTime"]).mean().mul(100).sort_values(ascending=False)
plt.figure(figsize=(6, 4))
overtime_rate.plot(kind="bar", color=["#d95f02", "#1b9e77"])
plt.title("Attrition Rate (%) by OverTime")
plt.xlabel("OverTime")
plt.ylabel("Attrition Yes (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/1_attrition_by_overtime.png", dpi=150)
plt.close()

# 2. JobRole vs Attrition Rate (%)
role_rate = y_num.groupby(df["JobRole"]).mean().mul(100).sort_values()
plt.figure(figsize=(8, 5))
role_rate.plot(kind="barh", color="#3b82f6")
plt.title("Attrition Rate (%) by JobRole")
plt.xlabel("Attrition Yes (%)")
plt.ylabel("JobRole")
plt.tight_layout()
plt.savefig("reports/figures/2_attrition_by_jobrole.png", dpi=150)
plt.close()

# 3. MonthlyIncome vs Attrition (Boxplot)
income_no = df.loc[df[target] == "No", "MonthlyIncome"].dropna()
income_yes = df.loc[df[target] == "Yes", "MonthlyIncome"].dropna()
plt.figure(figsize=(6, 4))
plt.boxplot([income_no, income_yes], tick_labels=["No", "Yes"])
plt.title("MonthlyIncome Distribution by Attrition")
plt.xlabel("Attrition")
plt.ylabel("MonthlyIncome")
plt.tight_layout()
plt.savefig("reports/figures/3_income_by_attrition.png", dpi=150)
plt.close()

# 4. Age vs Attrition (Boxplot)
age_no = df.loc[df[target] == "No", "Age"].dropna()
age_yes = df.loc[df[target] == "Yes", "Age"].dropna()
plt.figure(figsize=(6, 4))
plt.boxplot([age_no, age_yes], tick_labels=["No", "Yes"])
plt.title("Age Distribution by Attrition")
plt.xlabel("Attrition")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig("reports/figures/4_age_by_attrition.png", dpi=150)
plt.close()

# 5. TotalWorkingYears vs Attrition Rate (%) by experience bucket
exp_bins = pd.cut(
    df["TotalWorkingYears"],
    bins=[-1, 2, 5, 10, 20, 100],
    labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "21+ yrs"],
)
exp_rate = y_num.groupby(exp_bins, observed=False).mean().mul(100)
plt.figure(figsize=(7, 4))
exp_rate.plot(kind="bar", color="#6366f1")
plt.title("Attrition Rate (%) by TotalWorkingYears")
plt.xlabel("Experience Group")
plt.ylabel("Attrition Yes (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("reports/figures/5_attrition_by_experience.png", dpi=150)
plt.close()

print("\nSaved 5 charts in reports/figures/")
