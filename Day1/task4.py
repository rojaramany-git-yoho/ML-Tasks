from sklearn.datasets import load_breast_cancer as bc, load_iris as iris
from sklearn.model_selection import train_test_split as split
from sklearn.linear_model import LogisticRegression

# --- PART 1: Binary Logistic Regression (Breast Cancer) ---
x, y = bc(return_X_y=True)
x_train, x_test, y_train, y_test = split(x, y, test_size=0.2, random_state=42)

lr = LogisticRegression(max_iter=5000).fit(x_train, 
                                           y_train)
print("Accuracy:", round(lr.score(x_test, y_test), 2))

# --- PART 2: predict_proba vs predict (First 5 test rows) ---
probs = lr.predict_proba(x_test[:5])
preds = lr.predict(x_test[:5])
print("\nProbabilities [Class 0, Class 1]:\n", probs.round(3))
print("Default Predictions (0.5):", preds)

# --- PART 3: Change decision threshold from 0.5 to 0.3 ---
all_probs = lr.predict_proba(x_test)[:, 1]  # Probability of Class 1
pred_05 = (all_probs >= 0.5).astype(int)
pred_03 = (all_probs >= 0.3).astype(int)

print("\nClass 1 count at 0.5:", sum(pred_05))
print("Class 1 count at 0.3:", sum(pred_03))

# --- PART 4: Multi-class Logistic Regression (Iris - 3 flowers) ---
ix, iy = iris(return_X_y=True)
ix_train, ix_test, iy_train, iy_test = split(ix, iy, test_size=0.2, random_state=42)

iris_lr = LogisticRegression(max_iter=5000).fit(ix_train, iy_train)
print("\nIris Probability Table (3 flowers):\n", iris_lr.predict_proba(ix_test[:3]).round(3))
