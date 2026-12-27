from sklearn.datasets import  fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,root_mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

x,y = fetch_california_housing(return_X_y=True)
xtrain,xtest,ytrain,ytest =train_test_split( x,y, test_size=0.2, random_state=42)

#baseline

# base_predict=np.full_like(ytest,ytrain.mean(),dtype=float)
# base_mea = mean_absolute_error(ytest, base_predict)
# base_rmse= root_mean_squared_error(ytest,base_predict)
# base_r2=r2_score(ytest,base_predict)
# print("Meanbase line -->MEA:", base_mea, "RMSE:",base_rmse, "R2:", base_r2)

# LinearRegression
model={
    "lR_PRED" : LinearRegression().fit(xtrain,ytrain).predict(xtest),
    "rf_Pred" : RandomForestRegressor(random_state=42).fit(xtrain,ytrain).predict(xtest),
    "base_predict" : np.full_like(ytest,ytrain.mean(),dtype=float)
}

for name,pred in model.items():
    mea = mean_absolute_error(ytest,pred)
    rmse = root_mean_squared_error(ytest,pred)
    r2= r2_score(ytest,pred)
    print(name,"-->MAE:",round(mea,2), "RMSE:",round(rmse,2), "R2:",round(r2,2))
    
    plt.scatter(ytest,pred,alpha=0.4,label=name) #Predicted vs Actual
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual")
plt.legend()
plt.show()

for name,pred in model.items():
    plt.scatter(pred,ytest-pred,alpha=0.4,label=name)
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals")
plt.legend()
plt.show()

# MAE averages the size of all errors equally, treating every miss with the same weight.
# RMSE squares errors before averaging and then takes the square root, so big misses hurt much more.
# Both use the same unit as the target (for California Housing, 1.0 equals $100,000).
# An R-squared of 0.6 means the model explains 60% of the variation in house prices compared to 
#     just predicting the average.
