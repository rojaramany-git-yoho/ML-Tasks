from sklearn.datasets import load_breast_cancer as bc

x,y = bc(return_X_y=True)

print(x.shape)
print(y.shape)

from sklearn.model_selection import train_test_split as split

x_80,x_test20,y_80,y_test20 =split(x,y, test_size = 0.2, random_state=42 )
x_60_train,x_25_val,y_60_train,y_25_val=split(x_80,y_80, test_size=0.25,random_state=42)

print("Train 60%:",x_60_train.shape,
       "Validation 20%:",x_25_val.shape,
       "Test 20%:",x_test20.shape)

from sklearn.tree import DecisionTreeClassifier as decision
print("Depth".ljust(5), "Train_accuracy", "Validation_ccuracy")
depths = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

for depth in[1,3,5,10,None]:
   model= decision()
   model= decision(max_depth=depth, random_state=42)
   model.fit(x_60_train, y_60_train)
   
    
   train_acc = model.score(x_60_train,y_60_train)
   val_acc = model.score(x_25_val,y_25_val)

   print(str(depth).ljust(10), round(train_acc,2),"---->",round(val_acc,2))

   train_scores.append(train_acc)
   val_scores.append(val_acc)
   


import matplotlib.pyplot as plt
depth_lab=[str(d) for d in depths]
plt.plot (depth_lab, train_scores, label= "Train Accuracy")
plt.plot(depth_lab,val_scores,label="Validation_Accuracy")
plt.axvline("3",color="red", linestyle="--",label="Overfitting Begins")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# A separate test set is needed because tuning on the validation set subtly biases your final model choice.
# 1. During training (x_60_train), the tree directly learns patterns from the data.
# 2. During validation (x_25_val), you test different depths and pick max_depth = 3 because it scored best there.
# 3. Even though the tree never trained on validation rows, your choice of max_depth = 3 was guided by them.
# 4. Testing once on untouched data (x_test20) removes that bias and reveals how the model performs on brand-new cases.
# 5. Without this locked-away test set, you could mistake a lucky validation score for true real-world accuracy.