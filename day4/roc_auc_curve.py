from sklearn.metrics import roc_auc_score

y_true = [0, 0, 1, 1]
y_score = [0.1, 0.4, 0.35, 0.8]
print(roc_auc_score(y_true, y_score)) 