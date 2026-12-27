from  sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
X,_ = make_blobs(n_samples=300,centers=4,random_state=7)
Inertia= []
scores=[]
ks= range(2,9)
for k in ks:
   km = KMeans(k,random_state=7).fit(X)
   Inertia.append(km.inertia_)
   scores.append(silhouette_score(X,km.labels_))
  
plt.plot(ks, Inertia ,marker="o",label ="Inertia")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.title("Elbow Curve-Inertia",color = "Red")
plt.legend()
plt.show()

# • Calculate the silhouette score for each k and choose the best k
best_k = ks[scores.index(max(scores))]
for k,s in zip(ks,scores) :
    print( round(s,2) , k)
print("Best K:",best_k)    

# • Plot the final clusters with centroids (using *X.T)
best_km = KMeans(best_k, random_state=7).fit(X)
plt.scatter(*X.T, c=best_km.labels_)
plt.scatter(
    *best_km.cluster_centers_.T,
    c="red",
    marker="X",
    s=50,
    label="Centroids")
plt.title("Final Clusters", color="Red")
plt.legend()
plt.show()

# • Apply K-Means to Mall Customers style data
X_mall, _ = make_blobs(n_samples=200, centers=5,random_state=7)
km_mall = KMeans(5, random_state=7).fit(X_mall)

plt.scatter(*X_mall.T, c=km_mall.labels_)
plt.scatter(*km_mall.cluster_centers_.T, c="red", s=50, label="Centroids")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Mall Customer Segments", color="Red")
plt.legend()
plt.show()


# Each one matches the clusters in your graph:
# • [-8.5, 5.5] (Yellow) → Lowest Income, High Spend : Impulsive buyers who spend heavily despite very low earnings.
# • [-4.8, -0.3] (Green) → Low-Mid Income, Average Spend : Cautious everyday shoppers with modest budgets and steady spending.
# • [-1.2, 4.4] (Blue)   → Average Income, High Spend : Trend-focused shoppers who spend above their average income.
# • [0.0, -8.6] (Purple) → Average Income, Lowest Spend : Strict budgeters who earn an average income but rarely spend.
# • [9.4, 0.8]  (Teal)   → High Income, Average Spend : Wealthy conservative shoppers who spend moderately despite high earnings.
