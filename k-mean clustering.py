
# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Importing the dataset
df = pd.read_csv('Mall_Customers.csv')

print(df.head())

# Extracting variables
X = df.iloc[:, [3, 4]].values

# Finding optimal number of clusters using Elbow Method
wcss_list = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(X)
    wcss_list.append(kmeans.inertia_)

# Plotting Elbow Graph
plt.plot(range(1, 11), wcss_list)
plt.title('The Elbow Method Graph')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.show()

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Training K-Means model
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42
)

y_predict = kmeans.fit_predict(X_scaled)

# Visualizing clusters
plt.scatter(X[y_predict == 0, 0], X[y_predict == 0, 1],
            s=100, label='Cluster 1')

plt.scatter(X[y_predict == 1, 0], X[y_predict == 1, 1],
            s=100, label='Cluster 2')

plt.scatter(X[y_predict == 2, 0], X[y_predict == 2, 1],
            s=100, label='Cluster 3')

plt.scatter(X[y_predict == 3, 0], X[y_predict == 3, 1],
            s=100, label='Cluster 4')

plt.scatter(X[y_predict == 4, 0], X[y_predict == 4, 1],
            s=100, label='Cluster 5')

# Plotting centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    label='Centroids'
)

plt.title('Clusters of Customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()
