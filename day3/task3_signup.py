import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data=pd.DataFrame({
    'signup_date' : ['2025-01-15'] * 200,
    'last_purchase_date' : ['2026-01-07'] *200,
    "total_spend" : [2000,1600]*100,
    "visits": [4, 12] * 100,
     'churned': [0, 1] * 100
    })
data['signup_date']=pd.to_datetime(data['signup_date'])
data['last_purchase_date']=pd.to_datetime(data['last_purchase_date'])

data['Signup_Year']=data['signup_date'].dt.year   # Signup year
data['Signup_month']=data['signup_date'].dt.month
data['weekday']=data['signup_date'].dt.weekday  #weekday

today = pd.Timestamp("2026-12-23")

data['Days_since_last_purchase']=( today -data['last_purchase_date']).dt.days
data['spend_per_visit']=data['total_spend']/data['visits']

# Applying log
data['log_value'] = np.log1p(data['total_spend'])
print(data['log_value'].head())

print(data.head(10))

# plotting before and after histograms

# data[['total_spend','log_value']].hist(color= ['blue','green'])
plt.subplot(1,2,1)
data['total_spend'].hist(color='blue')
plt.title('Before')

plt.subplot(1,2,2)
data['log_value'].hist(color='green')
plt.title('After')
plt.show()

# ----------churning

features = [
    'Signup_Year',
    'weekday',
    'Days_since_last_purchase',
    'spend_per_visit',
    'log_value',
]

print(data[features].corrwith(data['churned']))

# spend_per_visit looks most useful because it separates customers by how much they 
#   spend per trip (500.0 vs 133.33) instead of just repeating raw totals.
# 1. It combines both total_spend and visits into one interaction signal that catches 
# high-value buyers even when they visit fewer times (₹2000 / 4 = ₹500 vs ₹1600 / 12 = ₹133.33).