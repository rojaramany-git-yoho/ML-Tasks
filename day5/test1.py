import os
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("IBM_data.csv")
target = "Attrition"

y_num = (df[target] == "Yes").astype(int)
top5 = (
    df.select_dtypes("number")
    .corrwith(y_num)
    .abs()
    .sort_values(ascending=False)
    .head(5)
    .index
)
print("Top 5:", list(top5))

os.makedirs("reports/figures", exist_ok=True)

for i, col in enumerate(top5, start=1):
    no_vals = df.loc[df[target] == "No", col].dropna()
    yes_vals = df.loc[df[target] == "Yes", col].dropna()

    plt.figure(figsize=(6, 4))
    plt.boxplot([no_vals, yes_vals], tick_labels=["No", "Yes"])
    plt.title(f"{col} vs {target}")
    plt.xlabel(target)
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"reports/figures/{i}_{col}.png")
    plt.close()
