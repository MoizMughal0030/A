import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('Iris.csv')

df.head()

# Basic Info
print(df.shape)
print(df.info())
print(df.describe())

# Missing Values
df.isnull().sum()

df.columns

# Class Distribution
df['Species'].value_counts().plot(kind='bar')
plt.title("Class Distribution")
plt.show()

# Histograms
df.hist(figsize=(10,8))
plt.suptitle("Feature Distributions")
plt.show()

# Boxplots
for col in df.columns[:-2]:
    df.boxplot(column=col, by='Species')
    plt.title(col)
    plt.suptitle('')
    plt.show()

corr = df.iloc[:, :4].corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

df.drop(inplace=True,axis=1,columns='Id')

from sklearn.preprocessing import LabelEncoder
# 1. Find categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
print("Categorical Columns:", cat_cols)
# 2. Apply Label Encoding
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# 3. Check result
df.head()

y=df.pop("Species")

x=df

print(x.head())

print(y.head())

# Pairwise Relationships (simple version)
pd.plotting.scatter_matrix(df.iloc[:,:4], figsize=(10,10))
plt.show()

from sklearn.model_selection import train_test_split
# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 4. Model
model = LogisticRegression(max_iter=200)

# 5. Training
model.fit(x_train, y_train)

# 6. Predictions
y_test_pred = model.predict(x_test)

# 7. Accuracy
test_acc = accuracy_score(y_test, y_test_pred)
print("Testing Accuracy:", test_acc)

from sklearn.svm import SVC

# Train SVM model with RBF kernel
svm = SVC(kernel='rbf', C=1, gamma='scale')
svm.fit(x_train, y_train)

# Make predictions
y_pred = svm.predict(x_test)

# Evaluate the model
print("SVM Accuracy:", accuracy_score(y_test, y_pred))

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score

# Initialize Model
DT = DecisionTreeClassifier()

# Train
ModelDT = DT.fit(x_train, y_train)

# Predict
PredictionDT = DT.predict(x_test)
print("Predictions:", PredictionDT)

# ================= TRAINING ACCURACY =================
print('====================DT Training Accuracy===============')
tracDT = DT.score(x_train, y_train)
print(f"Training Accuracy: {tracDT * 100:.2f}%")

# ================= TESTING ACCURACY =================
print('=====================DT Testing Accuracy=================')
teacDT = accuracy_score(y_test, PredictionDT)
print(f"Testing Accuracy: {teacDT * 100:.2f}%")

# ================= CONFUSION MATRIX =================
print('=====================Confusion Matrix=================')
cm = confusion_matrix(y_test, PredictionDT)
print(cm)

# ================= PRECISION =================
precision = precision_score(y_test, PredictionDT, average='weighted')
print(f"Precision: {precision:.4f}")

# ================= RECALL =================
recall = recall_score(y_test, PredictionDT, average='weighted')
print(f"Recall: {recall:.4f}")

# ================= F1 SCORE =================
f1 = f1_score(y_test, PredictionDT, average='weighted')
print(f"F1 Score: {f1:.4f}")

# ================= FULL REPORT =================
print('=====================Classification Report=================')
print(classification_report(y_test, PredictionDT))

df2 = pd.read_csv('car.csv')  # upload file in colab
df2.head()

print(df2.shape)
df2.info()
df2.describe()

df2.isnull().sum()

cat_cols = df2.select_dtypes(include=['object']).columns
cat_cols

from sklearn.preprocessing import LabelEncoder

for col in cat_cols:
    le = LabelEncoder()
    df2[col] = le.fit_transform(df2[col])

corr = df2.corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

sns.histplot(df2['price'], kde=True)
plt.title("Price Distribution")
plt.show()

sns.scatterplot(x=df2['horsepower'], y=df2['price'])
plt.show()

X2 = df2.drop('price', axis=1)
y2 = df2['price']
from sklearn.model_selection import train_test_split

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import r2_score

def run_all_regressors(X2_train, X2_test, y2_train, y2_test):

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(),
        "KNN": KNeighborsRegressor()
    }

    results = {}

    for name, model in models.items():
        # Train
        model.fit(X2_train, y2_train)

        # Predict
        y_pred = model.predict(X2_test)

        # Accuracy (R2 Score)
        r2 = r2_score(y2_test, y_pred)

        results[name] = r2
        print(f"{name} R2 Score: {r2:.4f}")

    return results

results = run_all_regressors(X2_train, X2_test, y2_train, y2_test)

df3 = pd.read_csv('wine-clustering.csv')
df3.head()

print(df3.shape)
df3.info()
df3.describe()

df3.isnull().sum()

df3.hist(figsize=(12,10))
plt.suptitle("Feature Distributions")
plt.show()

sns.scatterplot(x=df3['Alcohol'], y=df3['Malic_Acid'])
plt.title("Alcohol vs Malic Acid")
plt.show()

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df3_scaled = scaler.fit_transform(df3)

from sklearn.cluster import KMeans

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(df3_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(df3_scaled)

df3['Cluster'] = clusters
df3.head()

plt.scatter(df3['Alcohol'], df3['Malic_Acid'], c=df3['Cluster'])
plt.xlabel("Alcohol")
plt.ylabel("Malic Acid")
plt.title("Clusters Visualization")
plt.show()

df3['Cluster'].value_counts()
