
# ============================================================
# QUESTION 3: IRIS DATASET - K-MEANS CLUSTERING
# ============================================================

# PART 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ============================================================
# PART 1: DATA PREPROCESSING & EDA
# ============================================================

# 1. Load Iris Dataset Using Pandas

iris = load_iris(as_frame=True)

df = iris.data.copy()

# Species labels are kept separately for optional comparison
actual_species = iris.target

print("FIRST 5 ROWS:")

print(df.head())


# 2. Dataset Structure

print("\nDATASET INFORMATION:")

print(df.info())

print("\nDATASET SHAPE:")

print(df.shape)


# 3. Summary Statistics

print("\nSUMMARY STATISTICS:")

print(df.describe())


# 4. Check Missing Values

print("\nMISSING VALUES:")

print(df.isnull().sum())


# 5. Handle Missing Values

imputer = SimpleImputer(strategy="median")

df[df.columns] = imputer.fit_transform(df)

print("\nMISSING VALUES AFTER HANDLING:")

print(df.isnull().sum())


# ============================================================
# EDA VISUALIZATION
# ============================================================

# 6. Scatter Plot: Sepal Length vs Petal Length

plt.figure(figsize=(8, 5))

plt.scatter(
    df["sepal length (cm)"],
    df["petal length (cm)"],
    alpha=0.6
)

plt.xlabel("Sepal Length (cm)")

plt.ylabel("Petal Length (cm)")

plt.title("Sepal Length vs Petal Length")

plt.show()


# 7. Correlation Heatmap

plt.figure(figsize=(9, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Iris Dataset Correlation Heatmap")

plt.show()


# ============================================================
# FEATURE SELECTION AND STANDARDIZATION
# ============================================================

# 8. Define Features (X)

# Do not use target labels for training

X = df.copy()

print("\nFEATURES:")

print(X.head())


# 9. Standardization

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ============================================================
# PART 2: MODEL TRAINING
# ============================================================

# 10. Silhouette Method

silhouette_scores = []

k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_scores.append(score)

    print("K =", k, "Silhouette Score =", score)


# 11. Plot Silhouette Scores

plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")

plt.ylabel("Silhouette Score")

plt.title("Silhouette Method")

plt.xticks(list(k_values))

plt.show()


# 12. Select Optimal K

optimal_k = list(k_values)[
    np.argmax(silhouette_scores)
]

print("\nOptimal Number of Clusters:", optimal_k)


# 13. Train Final K-Means Model

final_model = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

cluster_labels = final_model.fit_predict(X_scaled)


# ============================================================
# PART 3: MODEL EVALUATION
# ============================================================

# 14. Silhouette Score

final_score = silhouette_score(
    X_scaled,
    cluster_labels
)

print("\nFINAL SILHOUETTE SCORE:")

print(final_score)


# 15. Cluster Distribution

print("\nCLUSTER DISTRIBUTION:")

print(pd.Series(cluster_labels).value_counts().sort_index())


# ============================================================
# CLUSTER CENTROIDS
# ============================================================

# 16. Get Cluster Centroids

centroids = final_model.cluster_centers_

print("\nCLUSTER CENTROIDS:")

print(centroids)


# 17. Plot Clustered Data Using First Two Features

plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=cluster_labels,
    cmap="viridis",
    alpha=0.6
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.xlabel("Sepal Length (Scaled)")

plt.ylabel("Sepal Width (Scaled)")

plt.title("K-Means Clustering with Centroids")

plt.legend()

plt.show()


# ============================================================
# PCA VISUALIZATION
# ============================================================

# 18. Reduce Features to 2 Dimensions

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

centroids_pca = pca.transform(centroids)


# 19. Plot PCA Clusters

plt.figure(figsize=(9, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=cluster_labels,
    cmap="viridis",
    alpha=0.6
)

plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("Iris K-Means Clustering using PCA")

plt.legend()

plt.show()


# ============================================================
# OPTIONAL: COMPARE WITH ACTUAL SPECIES
# ============================================================

# Actual species labels are used ONLY for interpretation
# They were NOT used during K-Means training.

comparison = pd.DataFrame({

    "Actual Species": actual_species.map(
        dict(enumerate(iris.target_names))
    ),

    "Cluster": cluster_labels

})

print("\nACTUAL SPECIES VS CLUSTERS:")

print(pd.crosstab(
    comparison["Actual Species"],
    comparison["Cluster"]
))
