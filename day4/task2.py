from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import roc_auc_score ,roc_curve ,precision_recall_curve,f1_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt 

X,y =make_classification(n_samples=1000,weights=[0.85,0.15],random_state=42)
Xtrain, Xtest, ytrain,ytest =train_test_split(X,y,test_size=0.3,random_state=42)

models= {
   "lr" : LogisticRegression(),
    "XGB" :XGBClassifier(random_state=42),
    "RF" :RandomForestClassifier(random_state=42)
    }
probs={}

for name ,model in models.items() :
    model.fit(Xtrain,ytrain)
    prob_val=model.predict_proba(Xtest)[:,1]
    probs[name]=prob_val

    auc=roc_auc_score(ytest, prob_val)
    print(name, "AUC", round(auc,2))

    # plotting 3roc curvesin one graph 
    fpr,tpr,_=roc_curve(ytest,prob_val)   # 3 value threshold is ignored by _, since its not needed for task
    plt.plot(fpr,tpr,label=name)
   
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show() 

for name,prob_val in probs.items():
    pre,rec,thr=precision_recall_curve(ytest,prob_val)
    
    best_thr,best_pre= None,None
    for p,r,t in zip(pre,rec,thr):
        if r>=0.80:
            best_thr, best_pre=t,p

    print(name, "threshold:", round(float(best_thr), 2), "precision:", round(best_pre, 2))
    f1 = f1_score(ytest, (prob_val >= best_thr).astype(int))
    print(name, "F1:", round(float(f1), 2))

    plt.plot(rec, pre, label=name )
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.show()



# Use F1 after picking a cutoff to get final 0 or 1 answers.
# Use F1 when false alarms and missed cases both matter on uneven data.
# Use AUC before picking a cutoff to see which model ranks 1s above 0s best.
# Don't trust AUC alone on very uneven data—check F1 too.

# Plot the precision-recall curve as well and say which curve is better for imbalanced data
# The Precision-Recall (PR) curve is better for imbalanced data because it ignores true negatives (TN) and directly shows how many
#    false alarms you get for every real positive you catch.