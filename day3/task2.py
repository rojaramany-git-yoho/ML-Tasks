
from sklearn.preprocessing import StandardScaler
import pandas as pd 
df = pd.DataFrame ({
'age': [25, None, 40, 35, None],
'income': [30000, 45000, None, 80000, 52000],
'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
'size': ['S', 'L', 'M', 'S', 'L']})
# StandardScaler
df[['income']] = StandardScaler().fit_transform(df[['income']])
print(df)
# MinMaxScaler
from sklearn.preprocessing import MinMaxScaler

df[['income']] = MinMaxScaler().fit_transform(df[['income']])

print (df[['income']])


# ---------------------------------------------


from sklearn.datasets import load_breast_cancer as bc
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


x,y = bc(return_X_y=True)
xtrain,xtest,ytrain,ytest =train_test_split(x,y ,test_size=0.2, random_state=42)

# without scaling:
without_scale_acc=KNeighborsClassifier().fit(xtrain,ytrain).score(xtest,ytest)
print("KNN Without Scaling Accuracy:", round(without_scale_acc,2))

dt_withoutscale=DecisionTreeClassifier(random_state=42).fit(xtrain,ytrain).score(xtest,ytest)

#with Scaling Standardscaler
std=StandardScaler()
xtrain_std=std.fit_transform(xtrain)
xtest_std=std.transform(xtest)
std_scale_acc=KNeighborsClassifier().fit(xtrain_std,ytrain).score(xtest_std,ytest)
print("With Std Scaling:",round(std_scale_acc,2))
dt_withscale=DecisionTreeClassifier(random_state=42).fit(xtrain_std,ytrain).score(xtest_std,ytest)

# with scaling MinMaxScaler

mm_scale_acc=make_pipeline(MinMaxScaler(),KNeighborsClassifier()).fit(xtrain,ytrain).score(xtest,ytest)
dt_withscale_mm=make_pipeline(MinMaxScaler(),DecisionTreeClassifier(random_state=42)).fit(xtrain,ytrain).score(xtest,ytest)
print("With MM Scaling:",round(mm_scale_acc,2))
print("In decision tree scaling Not works.")
print("w-o scale",round(dt_withoutscale,2))
print("w-t scale",round(dt_withscale,2))
print("w-t scale",round(dt_withscale_mm,2))

# why doesn't value change
# Scaling shifts and stretches numbers in a column without ever changing 
# their smallest-to-largest order.
# Because a Decision Tree only splits rows by order, the cutoff number
# shifts by the same formula while every row goes down the exact same branch