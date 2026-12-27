from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score, f1_score,recall_score,classification_report,confusion_matrix
from sklearn.dummy import DummyClassifier
X,y=make_classification(weights=[0.95, 0.05])

d=DummyClassifier(strategy='most_frequent').fit(X,y).predict(X)

print(accuracy_score(y,d),precision_score(y,d,zero_division=0),f1_score(y,d))

# LogisticRegression
A1=LogisticRegression().fit(X,y).predict(X)
print(classification_report(y,A1))
print(confusion_matrix(y,A1))

# Show how class_weight='balanced' changes recall and F1

m2=LogisticRegression(class_weight='balanced').fit(X,y).predict(X)
print(classification_report(y, m2))
print(confusion_matrix(y, m2))


# Explain TP, FP, FN, TN in the confusion matrix using a fraud example
# In a credit card or UPI fraud detector, label 1 means fraud 
# and 0 means a normal payment.

# Actual \ Predicted	Predicted 0 (Normal)	Predicted 1 (Fraud)
# Actual 0 (Normal)	TN — Approved safely	FP — False alarm
# Actual 1 (Fraud)	FN — Missed fraud	TP — Caught fraud

