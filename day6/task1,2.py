import pandas as pd 
from sklearn.model_selection import train_test_split ,cross_val_score
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import numpy as np
import joblib

df=pd.read_csv('Telco-Customer-Churn.csv')
target = 'Churn'

# Clean non-numeric quirks before splitting
df = df.drop(columns=['customerID'])
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

X = df.drop(columns= ['Churn'])
y = df['Churn']

print(df.isna().sum())
print(df.dtypes)
print(df.eq(' ').sum())


# WRONG WAY: Impute + scale on full X before splitting (data leakage)
num_cols = X.select_dtypes(include='number').columns
cat_cols = X.select_dtypes(exclude='number').columns

num_steps= make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
X[num_cols] = num_steps.fit_transform(X[num_cols])
cat_steps= OneHotEncoder()

leaky_prep= ColumnTransformer([
    ('num', num_steps, num_cols),
    ('cat', cat_steps, cat_cols),
])

leaky_model = make_pipeline(leaky_prep, LogisticRegression(max_iter=1000))
leaky_val_acc = leaky_model.fit(Xtrain, ytrain).score(Xval, yval)

print("leaky_val_acc:", leaky_val_acc)
# ---------------------------------------------------
# Interaction :

def add_col (t):
    t['avg_monthly_from_total'] = t['TotalCharges'] / (t['tenure'] + 1)
    t['charge_diff'] = t['MonthlyCharges'] - t['avg_monthly_from_total']
    return t
df = add_col(df)

df['TotalCharges_log'] = np.log1p(df['TotalCharges'])

# /-------task2---
ord_steps = OrdinalEncoder(
    categories=[['Month-to-month', 'One year', 'Two year']],
    handle_unknown='use_encoded_value',
    unknown_value=-1,
)
# -------task2---/
cat_steps= OneHotEncoder()

Xtemp,Xtest,ytemp,ytest=train_test_split(X,y, test_size= 0.2, random_state=42, stratify=y)
Xtrain,Xval,ytrain,yval= train_test_split(Xtemp,ytemp,test_size=0.25, random_state=42,stratify=ytemp)



# Correct way
# Split the data into train, validation and test (60/20/20, random_state=42, stratified) and put
# the test set aside

Xtemp,Xtest,ytemp,ytest=train_test_split(X,y, test_size= 0.2, random_state=42, stratify=y)
Xtrain,Xval,ytrain,yval= train_test_split(Xtemp,ytemp,test_size=0.25, random_state=42,stratify=ytemp)

# Show overfitting: train a DecisionTreeClassifier with max_depth 1, 3, 5, 10 and None
# and plot train vs validation accuracy

# Fill missing TotalCharges using only Xtrain's median  --- to avoid data leakage we fill total charge value with median of 
# train median..This is correct methods. we should not fill the missing values before splitting.

num_cols = Xtrain.select_dtypes(include='number').columns
cat_cols = Xtrain.select_dtypes(exclude='number').columns

num_steps= make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
cat_steps= OneHotEncoder()

prep= ColumnTransformer([
    ('num', num_steps, num_cols),
    ('cat', cat_steps, cat_cols),
])

dep_value = [1,3,5,10,None]
train_scores=[]
val_scores =[]
for depth in dep_value:
    model= make_pipeline(prep, DecisionTreeClassifier(max_depth=depth,random_state=42))
    train_acc=model.fit(Xtrain,ytrain).score(Xtrain,ytrain)
    val_acc = model.score(Xval,yval)

    print(str(depth).ljust(10), round(train_acc,2),"---->",round(val_acc,2))
    train_scores.append(train_acc)
    val_scores.append(val_acc)

depth_lab=[str(d) for d in dep_value]
plt.plot (depth_lab, train_scores, label= "Train Accuracy")
plt.plot(depth_lab,val_scores,label="Validation_Accuracy")
plt.axvline("5",color="red", linestyle="--",label="Overfitting Begins")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# Run 5-fold cross_val_score for a LogisticRegression and report mean and standard
# deviation

model=make_pipeline(prep,LogisticRegression(max_iter=5000))
score=cross_val_score(model,Xtrain,ytrain,cv=5)
print("5 fold accuracy:",score.round(2))
print("Mean:",round(score.mean(),3))

print("Standard Deviation:",round(score.std(),3))

#------task2-------
model.fit(Xtrain, ytrain)
joblib.dump(model,'model.joblib')
model_load=joblib.load('model.joblib')

Xtest.head(3).to_csv("new_customers.csv", index=False)
new_df=pd.read_csv("new_customers.csv")
new_df=add_col(new_df)
print(new_df)

prediction =model_load.predict_proba(new_df)[:,1]

print(prediction.round(3))

# -------task1--------
# Explanation on data leakage :
# 1. Scaling before train_test_split computes the median, mean, and standard deviation 
#    using Xval and Xtest rows, leaking unseen data statistics into training.
# 2. Fitting inside make_pipeline after splitting calculates those values on Xtrain alone, 
#   applies those frozen numbers to transform Xval and Xtest.
# 3. On a large, well-mixed dataset like Telco Churn, the two validation accuracies often
#   look almost identical, which makes leakage easy to miss.
# 4. On smaller, skewed, or shifting real-world data, pre-split scaling inflates validation scores and 
#   masks drops you will hit in production.




# Spam detection	Supervised
# Customer segmentation	Unsupervised	
# House price prediction	Supervised	
# Anomaly detection	Unsupervised	



# The 7-Step ML Workflow

# 1. Define the problem: Set target = 'Churn' ('Yes' / 'No') as a supervised binary classification task to
#     predict whether a telecom customer will leave, using accuracy across splits to compare models.
# 2. Load and inspect the data: Read Telco-Customer-Churn.csv, drop customerID, convert TotalCharges 
#     with pd.to_numeric(..., errors='coerce') so the 11 hidden " " spaces become NaN, separate X and y, and 
#     check df.isna().sum(), df.dtypes, and df.eq(' ').sum().
# 3. Split the data before preprocessing: Run two stratified train_test_split calls
#     (test_size=0.2 then test_size=0.25, random_state=42) to create a 60/20/20 Xtrain / Xval / Xtest split and lock Xtest, ytest away (using X_leaky = X.copy() in the leakage demo so the real X stays untouched).
# 4. Build a leak-free preprocessing pipeline: Separate num_cols and cat_cols on Xtrain and combine
#     make_pipeline(SimpleImputer(strategy='median'), StandardScaler()) with OneHotEncoder() inside ColumnTransformer (prep), 
#     so medians, scales, and categories are learned from training rows only.
# 5. Diagnose overfitting across tree depths: Wrap prep and DecisionTreeClassifier(max_depth=depth, random_state=42) in make_pipeline 
#     for max_depth values [1, 3, 5, 10, None], compare train vs. validation accuracy, and plot both curves with a dashed marker at "5" where overfitting begins.
# 6. Validate a second model with cross-validation: Wrap prep and LogisticRegression(max_iter=5000) in
#     make_pipeline and run 5-fold cross_val_score on Xtrain, ytrain, recording the five fold scores along with their mean and standard deviation.
# 7. Evaluate once on the held-out test set: After picking the winning model from validation and 
#     cross-validation, fit it once on Xtrain, ytrain and score it once on the untouched Xtest, ytest to measure final unseen performance