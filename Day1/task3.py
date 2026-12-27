from sklearn.datasets import load_diabetes as dia
from sklearn.model_selection import train_test_split as split
from sklearn.linear_model import LinearRegression,Ridge,Lasso

x,y= dia(return_X_y=True)

# Load the diabetes dataset and split 80/20

x_train,x_test,y_train,y_test= split(dia().data ,dia().target ,test_size =0.2,random_state = 42)

# Train LinearRegression and print the 5 largest coefficients with feature names

lr =LinearRegression().fit(x_train,y_train)
pair=sorted(zip(abs(lr.coef_).round(2) ,dia().feature_names),reverse=True)[:5]

for val, name in pair:
    print(name, ":", float(val))

# Train Ridge(alpha=1.0) and Lasso(alpha=0.1)
rd = Ridge(alpha=1.0).fit(x_train,y_train)
las = Lasso(alpha=0.1).fit(x_train,y_train)

# compare coefficients and test RMSE

print("rd.coeff",(sorted((zip(map(float,abs(rd.coef_).round(2)),dia().feature_names)), reverse=True))[:5])
print("las.coeff",(sorted((zip(map(float,abs(las.coef_).round(2)),dia().feature_names)), reverse=True))[:5])

#  tableformat comparison
print("feature_name".ljust(14), "rd.coeff".ljust(12), "las.coeff")
names = dia().feature_names
for t_name ,r,l in zip(names, rd.coef_,las.coef_):
    print(t_name,"---->",round(float(r),2),"---->",round(float(l),2)) 

from sklearn.metrics import root_mean_squared_error as rmse

lr_rmse= rmse(y_test,lr.predict(x_test))
print("Linear RMSE:", round(lr_rmse,2))

rd_rmse=rmse(y_test,rd.predict(x_test))
print("Ridge RMSE:", round(rd_rmse,2))

las_rmse=rmse(y_test,las.predict(x_test))
print("Lasso RMSE:", round(las_rmse,2))

# Count how many Lasso coefficients became exactly zero and explain why

print("Zero lasso coefficients:",(las.coef_ == 0).sum())

# age, s1, and s4 become 0.0 at alpha=0.1


# Here are 3 -simple steps on how to read (interpret) any coefficient:
# 1. Sign (+ or -): + means both go up together; - means when one goes up, the other goes down.
# 2. Size: A bigger number means a stronger effect (0 means no effect).
# 3. Change: Adding 1 to the feature changes the answer by that exact number.