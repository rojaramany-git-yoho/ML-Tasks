import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer

df = pd.DataFrame({
'age': [25, None, 40, 35, None],
'income': [30000, 45000, None, 80000, 52000],
'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
'size': ['S', 'L', 'M', 'S', 'L']})

imputer = SimpleImputer(strategy="median")
result = imputer.fit_transform(df[['age']])
result_df = pd.DataFrame (result,columns=['age'])
print(result_df)

df['city']= SimpleImputer(strategy='most_frequent').fit_transform(df[['city']]).ravel()
print(df['city'])

# -------------KNNI on numeric columns
df[['age','income']]=KNNImputer(n_neighbors=2).fit_transform(df[['age','income']])
print(df)

# One hot 
from sklearn.preprocessing import OneHotEncoder

encoder=OneHotEncoder(sparse_output=False)
result=encoder.fit_transform(df[['city']])
print(result)

# OrdinalEncoder
from sklearn.preprocessing import OrdinalEncoder
result=OrdinalEncoder().fit_transform(df[['size']])
print(result)

# LabelEncoder
from sklearn.preprocessing import LabelEncoder
result=LabelEncoder().fit_transform(df['size'])
print(result)

# LabelEncoder shouldn't be used for input features (X) because it turns unrelated text labels 
# into ordered numbers (0, 1, 2), making models invent fake math relationships 
# between categories—and it can't handle multiple columns or unseen test values.


