from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer as bc
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split as split


x,y = bc(return_X_y=True)
model=LogisticRegression(max_iter=5000)
score=cross_val_score(model,x,y,cv=5)
print("5 fold accuracy:",score.round(2))
print("Mean:",round(score.mean(),3))

print("Standard Deviation:",round(score.std(),3))

# ---------------------------------

from sklearn.preprocessing import StandardScaler

# Leakage

# scaler
scaler =StandardScaler()
x_scaled=scaler.fit_transform(x)
# split
x_train,x_test,y_train,y_test= split(x,y,test_size=0.2, random_state= 42)
leak_score = LogisticRegression(max_iter=5000).fit(x_train,y_train).score(x_test,y_test)

# rightmethod fit on train
# split
x_train,x_test,y_train,y_test= split(x,y,test_size=0.2, random_state= 42)
# scale
scaler=StandardScaler()
x_train_clean=scaler.fit_transform(x_train)
x_test_clean=scaler.fit_transform(x_test)
clean_score = LogisticRegression(max_iter=5000).fit(x_train_clean,y_train).score(x_test_clean,y_test)

print("Leak Score:",round(leak_score,3))
print("Clean Score:",round(clean_score,3))

# • Spam detection: Supervised (trained on emails already labeled spam or not spam).
# • Customer segmentation: Unsupervised (groups shoppers by behavior without pre-existing labels).
# • House price prediction: Supervised (learns from past houses with known sale prices).
# • Anomaly detection: Unsupervised (spots unusual patterns when normal vs. fraud labels are missing).
