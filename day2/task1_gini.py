from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
import matplotlib.pyplot as plt

x,y = load_wine(return_X_y=True)
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3,random_state=42)


# Gini and  'entropy'  test accuracy
for c in ['gini', 'entropy']:
    acc = DecisionTreeClassifier(criterion=c,random_state=42).fit(xtrain,ytrain).score(xtest,ytest)
    print(c,"Accuracy" , round(acc,2))

# Tune max_depth and min_samples_leaf
best = max((DecisionTreeClassifier(max_depth=d,min_samples_leaf=l).fit(xtrain,ytrain).score(xtest,ytest),d,l)
    for d in [1,2,3] for l in [2,3,4])
# print("Best Accuracy,depth,leaf :" , round(best,2))

acc, depth, leaf = best
print("Best Accuracy, depth, leaf:", round(acc, 2), depth, leaf)

#  plot_tree
wine = load_wine()
tree = DecisionTreeClassifier(max_depth=3,random_state=42).fit(xtrain,ytrain)
plot_tree(tree,max_depth=3,feature_names=wine.feature_names)
plt.show()

# top5 features
top5= sorted(zip(tree.feature_importances_,wine.feature_names),reverse =True)[:5]
print( "5 important Feature")
for score, name in top5:
    print(name,(round(score,2)))

# for x in top5:
#     print(x)

#  tree sorts wines by asking two quick yes/no questions about their chemical makeup:
# 1. First Split (Color): Is the wine's color light (color_intensity <= 3.82)?
# 	• Yes (Left): Most of these light wines are Type 1.
# 	• No (Right): These darker wines are a mix of Type 0 and Type 2.
# 2. Second Split (Follow-up Check):
# 	• For the Light Wines (Left): Is proline <= 1010? Almost all stay in Type 1, except one wine with very
#        high proline that gets sorted into Type 0.
# 	• For the Dark Wines (Right): Are flavanoids <= 1.4? Low-flavanoid wines are cleanly sorted into Type 2,
#       while high-flavanoid wines move down as mostly Type 0.


# Gini impurity measures how mixed up a group is.
# • 0 means every item is the same (completely pure).
# • A higher number means items are mixed together, so the tree tries to split them into cleaner groups.