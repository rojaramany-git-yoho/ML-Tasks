from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.impute import SimpleImputer
import pandas as pd
from sklearn.model_selection import train_test_split ,cross_val_score
from sklearn.compose import ColumnTransformer

df = pd.DataFrame({
'age': [25, None, 40, 35, None]*2,
'income': [30000, 45000, None, 80000, 52000]*2,
'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi']*2,
'size': ['S', 'L', 'M', 'S', 'L']*2,
'bought':[0, 1, 1, 1, 0]*2 })

X = df.drop(columns='bought')
y = df['bought']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_steps=make_pipeline(SimpleImputer(strategy='mean'),StandardScaler())
cat_steps=make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore'))

prep=ColumnTransformer([
    ('Numbers', num_steps, ['age', 'income']),
    ('Categories',cat_steps,['city','size'])
],verbose_feature_names_out=False)


train_ready=prep.fit_transform(X_train)

print(train_ready)
out=pd.DataFrame( train_ready,columns=prep.get_feature_names_out()).round(2)
print(out.to_string())

model = make_pipeline(prep, LogisticRegression())

print("Trained model :",model.fit(X_train, y_train).score(X_test,y_test))

print("Predicted:", model.predict(X_train))
print("Actual:   ", y_train.tolist())
print("Score:    ", model.score(X_train, y_train))

# Yes—the first line (0.0) is scoring X_test (1 unseen row it missed: 0 / 1), while the bottom line (1.0) is 
# scoring X_train (the 4 rows it just learned from: 4 / 4).

# Predicted and Actual match on all 4 rows because you tested the model on X_train—the exact same 4 rows (with 7 columns) it just 
# studied during model.fit(X_train, y_train).

# 5 fold
scores= cross_val_score(model,X,y,cv=5)
print("Scores:", scores)
print("Pipeline CV Accuracy ", scores.mean() , "+/-", scores.std().round(2))

# ---------------------pipeline

model.fit(X, y)

new_rows = pd.DataFrame({
    'age': [28, None, 42],
    'income': [48000, 75000, None],
    'city': ['Chennai', 'Bengaluru', 'Mumbai'],
    'size': ['M', 'S', 'L'],
})

preds = model.predict(new_rows)
probs = model.predict_proba(new_rows)

results = new_rows.copy()
results['predicted_bought'] = preds
results['prob_buy'] = probs[:, 1].round(3)

print("preds:", preds)
print(results.to_string(index=False))

# joblib
import joblib

joblib.dump(model, 'model.joblib')
loaded=joblib.load('model.joblib')

print(loaded.predict(new_rows))

# I just want to print the rows so 
out = new_rows.assign(bought=loaded.predict(new_rows))
print(out.to_string(index=False))
