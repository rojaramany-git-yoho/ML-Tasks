from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score 
from sklearn.model_selection import train_test_split ,GridSearchCV ,RandomizedSearchCV
import time
import pandas as pd 

X, y = make_classification(
    n_samples=600, weights=[0.85, 0.15], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
#grid search
t0=time.perf_counter()
grid= {
    "n_estimators" :[100,200] ,
    "max_depth": [None,5,10],
    "min_samples_leaf":[1,2,4]
    }
grid_search=GridSearchCV(RandomForestClassifier(random_state=42),grid,cv=5,scoring="f1")
grid_search.fit(X_train,y_train)
grid_time= time.perf_counter() -t0

print("Grid Time:", grid_time)
print("Grid Best settings:",grid_search.best_params_)
print("Grid Best Score:",grid_search.best_score_)
#Randomized search
t0=time.perf_counter()
wide_grid = {
    "n_estimators": [50, 100, 150, 200, 300, 400, 500],
    "max_depth": [None, 3, 5, 8, 10, 15, 20],
    "min_samples_leaf": [1, 2, 3, 4, 6, 8, 10],
}    
rand_search=RandomizedSearchCV(RandomForestClassifier(random_state=42),wide_grid,n_iter=20,cv=5,scoring='f1')
rand_search.fit(X_train,y_train)
rand_time=time.perf_counter()-t0

print("Rand Time:", rand_time)
print("Rand Best settings:",rand_search.best_params_)
print("Rand Best Score:",rand_search.best_score_)

# cross-validation results as a DataFrame
cv_df=pd.DataFrame(rand_search.cv_results_ )[[
    "rank_test_score",
    "mean_test_score",
    "std_test_score",
    "param_n_estimators",
    "param_max_depth",
    "param_min_samples_leaf"
]].sort_values("rank_test_score")
print("RandomizedSearchCV results (top 5):")
print(cv_df.head().to_string(index=False))

# Evaluate the best model once on the test set

best_search= (rand_search 
              if rand_search.best_score_>= grid_search.best_score_
                
                else grid_search)

best_model=best_search.best_estimator_
y_pred = best_model.predict(X_test)

Final_F1_Score=f1_score(y_test,y_pred)
print("FinalScore:",round(Final_F1_Score,3))

# # Write 3 lines on why you must not tune on the test set
# Picking settings based on the test set leaks its answers into model choices.
# Test score then looks better than it really is and stops measuring real-world performance.
# Should Tune with cross-validation on the training data, and touch the test set once at the very end.