from sklearn.datasets import load_wine as wine
from sklearn.model_selection import train_test_split as split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

x,y =wine(return_X_y=True)
xtrain,xtest,ytrain,ytest=split(x,y,test_size=0.3,random_state=42)
rf=RandomForestClassifier (n_estimators=200, oob_score=True,random_state=42).fit(xtrain,ytrain)

print("OOB Score:",round(rf.oob_score_,2))
print("RF Accuracy:",rf.score(xtest,ytest))

# compare with the single tree
tree= DecisionTreeClassifier(random_state=42).fit(xtrain,ytrain)

print("Single Tree Accuracy:",round(tree.score(xtest,ytest),2))

# Try n_estimators of 10, 50, 100, 300 and plot accuracy
est =[10,50,100,300]
scores=[]
for n in est:
  rf= RandomForestClassifier(n_estimators=n, random_state=42)
  rf.fit(xtrain,ytrain)
  scores.append(rf.score(xtest,ytest))

plt.plot(est,scores,marker='o')
plt.xlabel("n_estimators")
plt.ylabel("Accuracy")
plt.show()

plt.barh(wine().feature_names,rf.feature_importances_,label="Feature Importance")
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# Bootstrap Aggregation (Bagging) trains many trees on different random samples of-
# -data and takes a majority vote for the final answer.

# Why a Forest Overfits Less

# • Different Views of Data: Each tree sees a slightly different random mix of 
#       training rows (picked with replacement), so one weird outlier cannot fool all of them.
# • Errors Cancel Out: One tree memorizes noise and makes mistakes, but combining hundreds of
#    trees averages out those random errors.
# • Wisdom of the Crowd: Just like asking 200 people instead of 1 person, the group's majority 
#       vote is much steadier and more accurate on new data.
  