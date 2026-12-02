
# ==========================================
# QUESTION 1: CALIFORNIA HOUSING REGRESSION
# ==========================================

# PART 1: DATA PREPROCESSING & EDA

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score


# 2. Load dataset
housing = fetch_california_housing(as_frame=True)

df = housing.frame

# 3. Display dataset structure
print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nDataset Shape:")
print(df.shape)


# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
imputer = SimpleImputer(strategy='mean')

df[df.columns] = imputer.fit_transform(df)


# 5. Exploratory Data Analysis (EDA)

# Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(df['MedInc'], df['MedHouseVal'], alpha=0.3)
plt.xlabel('Median Income')
plt.ylabel('House Value')
plt.title('Median Income vs House Value')
plt.show()


# Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()


# 6. Separate Features and Target
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


# 7. Standardization
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# PART 2: MODEL TRAINING

# 8. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 9. Linear Regression Model
lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)


# 10. Decision Tree Regression Model
dt = DecisionTreeRegressor(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)


# PART 3: MODEL EVALUATION & VISUALIZATION

# 11. Evaluate Linear Regression
lr_mse = mean_squared_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

print("\n===== LINEAR REGRESSION =====")
print("MSE:", lr_mse)
print("R2 Score:", lr_r2)


# 12. Evaluate Decision Tree
dt_mse = mean_squared_error(y_test, dt_pred)
dt_r2 = r2_score(y_test, dt_pred)

print("\n===== DECISION TREE REGRESSION =====")
print("MSE:", dt_mse)
print("R2 Score:", dt_r2)


# 13. Actual vs Predicted - Linear Regression
plt.figure(figsize=(7, 5))
plt.scatter(y_test, lr_pred, alpha=0.4)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Linear Regression: Actual vs Predicted')
plt.show()


# 14. Actual vs Predicted - Decision Tree
plt.figure(figsize=(7, 5))
plt.scatter(y_test, dt_pred, alpha=0.4)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Decision Tree: Actual vs Predicted')
plt.show()


# 15. Model Comparison
results = pd.DataFrame({
    'Model': ['Linear Regression', 'Decision Tree'],
    'MSE': [lr_mse, dt_mse],
    'R2 Score': [lr_r2, dt_r2]
})

print("\n===== MODEL COMPARISON =====")
print(results)


# 16. Best Model
if lr_r2 > dt_r2:
    print("\nLinear Regression performs better.")
else:
    print("\nDecision Tree performs better.")
