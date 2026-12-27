from sklearn.datasets import load_breast_cancer as bc
from sklearn.model_selection import train_test_split as split
from xgboost import XGBClassifier,plot_importance
import matplotlib.pyplot as plt

# Load data
x,y = bc(return_X_y=True)
xtrain,xval,ytrain,yval = split(x,y,test_size=0.3,random_state=42)
print("Learn Rate |" "Best Iter|" "Test Acc")
for lr, trees in [(0.3,100),(0.1,300),(0.03,1000)]:
    model= XGBClassifier(learning_rate =lr,
                         n_estimators = trees,
                         early_stopping_rounds=20,
                         random_state =42)
    model.fit(xtrain,ytrain,eval_set=[(xval,yval)],verbose=False)
    acc=model.score(xval,yval)
    
    print(lr,"|",model.best_iteration,"|" ,round(acc,2))

print(model.feature_importances_.round(4)[:5])

model.get_booster().feature_names = list(bc().feature_names)
plot_importance(model,max_num_features=15,height=0.5)
plt.tight_layout()
plt.show() 

# Gradient Boosting vs Random Forest

# Gradient boosting builds trees one by one so each new tree fixes the previous tree's mistakes.
# Random forest builds many independent trees at the same time and takes a group vote.
# Gradient boosting often gives higher accuracy, while random forest is safer against messy data and overfitting.
# Random forest works well right out of the box, whereas gradient boosting needs -
#   -more careful settings to perform best.