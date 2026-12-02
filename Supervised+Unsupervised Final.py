
# ==========================================
# Q3: EDA, PREPROCESSING AND K-MEANS CLUSTERING
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================================
# PART 1: LOAD DATASET
# ==========================================

df = pd.read_csv("sales.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# PART 2: DATA PREPROCESSING
# ==========================================

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows with missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Handle missing Description
df["Description"] = df["Description"].fillna("Unknown")

# Convert InvoiceDate into datetime
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

# Remove invalid dates
df = df.dropna(subset=["InvoiceDate"])

# Remove invalid Quantity and UnitPrice
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Create TotalPrice column
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

print("\nCleaned Dataset:")
print(df.head())

# ==========================================
# PART 3: HANDLE OUTLIERS USING IQR
# ==========================================

for col in ["Quantity", "UnitPrice", "TotalPrice"]:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nDataset After Outlier Removal:")
print(df.shape)

# ==========================================
# PART 4: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# Scatter Plot: Quantity vs TotalPrice
plt.figure(figsize=(8, 5))
plt.scatter(df["Quantity"], df["TotalPrice"])
plt.xlabel("Quantity")
plt.ylabel("Total Price")
plt.title("Quantity vs Total Price")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

# Sales by Country
country_sales = df.groupby("Country")["TotalPrice"].sum()
print("\nSales by Country:")
print(country_sales.sort_values(ascending=False).head(10))

country_sales.sort_values(ascending=False).head(10).plot(
    kind="bar", figsize=(9, 5)
)
plt.title("Top 10 Countries by Sales")
plt.ylabel("Total Sales")
plt.show()

# Top Products
product_sales = df.groupby("Description")["TotalPrice"].sum()

print("\nTop 10 Products:")
print(product_sales.sort_values(ascending=False).head(10))

# Sales by Month
df["Month"] = df["InvoiceDate"].dt.month

monthly_sales = df.groupby("Month")["TotalPrice"].sum()

print("\nMonthly Sales:")
print(monthly_sales)

monthly_sales.plot(kind="bar", figsize=(8, 5))
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.show()

# ==========================================
# PART 5: CUSTOMER AGGREGATION
# ==========================================

customer_data = df.groupby("CustomerID").agg({

    "InvoiceNo": "nunique",
    "Quantity": "sum",
    "TotalPrice": "sum"

}).reset_index()

customer_data.columns = [
    "CustomerID",
    "TotalOrders",
    "TotalQuantity",
    "TotalSpending"
]

print("\nCustomer Data:")
print(customer_data.head())

# ==========================================
# PART 6: TRAIN TEST SPLIT
# ==========================================

X = customer_data[
    ["TotalOrders", "TotalQuantity", "TotalSpending"]
]

X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

# ==========================================
# PART 7: FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# ==========================================
# PART 8: ELBOW METHOD
# ==========================================

inertia = []

for k in range(1, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_train_scaled)

    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# ==========================================
# PART 9: APPLY K-MEANS CLUSTERING
# ==========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans.fit(X_train_scaled)

# Predict clusters
train_labels = kmeans.predict(X_train_scaled)

test_labels = kmeans.predict(X_test_scaled)

# ==========================================
# PART 10: DISPLAY CLUSTERS
# ==========================================

train_results = X_train.copy()
train_results["Cluster"] = train_labels

test_results = X_test.copy()
test_results["Cluster"] = test_labels

print("\nTraining Cluster Results:")
print(train_results.head())

print("\nTesting Cluster Results:")
print(test_results.head())

print("\nTraining Cluster Distribution:")
print(train_results["Cluster"].value_counts())

print("\nTesting Cluster Distribution:")
print(test_results["Cluster"].value_counts())

# ==========================================
# PART 11: PCA VISUALIZATION
# ==========================================

pca = PCA(n_components=2)

reduced_data = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(8, 5))

plt.scatter(
    reduced_data[:, 0],
    reduced_data[:, 1],
    c=train_labels,
    cmap="viridis"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Customer Segmentation using K-Means and PCA")
plt.colorbar(label="Cluster")
plt.show()

# ==========================================
# END
# ==========================================

print("\nK-Means Customer Segmentation Completed!")
