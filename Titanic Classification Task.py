
# ============================================================
# QUESTION 2: TITANIC CLASSIFICATION
# ============================================================

# PART 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# PART 1: DATA PREPROCESSING & EDA
# ============================================================

# 1. Load Titanic Dataset

df = sns.load_dataset("titanic")

print("FIRST 5 ROWS:")
print(df.head())


# 2. Dataset Structure

print("\nDATASET INFORMATION:")

df.info()

print("\nDATASET SHAPE:")

print(df.shape)


# 3. Summary Statistics

print("\nSUMMARY STATISTICS:")

print(df.describe(include="all"))


# 4. Check Missing Values

print("\nMISSING VALUES:")

print(df.isnull().sum())


# 5. Survival Count Plot

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="survived")

plt.title("Titanic Survival Count")

plt.xlabel("Survived (0 = No, 1 = Yes)")

plt.ylabel("Number of Passengers")

plt.show()


# 6. Correlation Heatmap

plt.figure(figsize=(10, 7))

correlation = df.select_dtypes(
    include=np.number
).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Titanic Correlation Heatmap")

plt.show()


# ============================================================
# DATA CLEANING AND FEATURE SELECTION
# ============================================================

# 7. Select Features (X) and Target (y)

X = df[
    [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked"
    ]
]

y = df["survived"]


# 8. Identify Numerical and Categorical Features

numerical_features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

categorical_features = [
    "sex",
    "embarked"
]


# 9. Handle Missing Values and Standardize Numerical Features

numeric_pipeline = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())

])


# 10. Encode Categorical Features

categorical_pipeline = Pipeline([

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(handle_unknown="ignore"))

])


# 11. Combine Both Pipelines

preprocessor = ColumnTransformer([

    ("numeric", numeric_pipeline, numerical_features),

    ("categorical", categorical_pipeline, categorical_features)

])


# ============================================================
# PART 2: MODEL TRAINING
# ============================================================

# 12. Split Dataset into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)

print("\nTraining Data:", X_train.shape)

print("Testing Data:", X_test.shape)


# ============================================================
# 13. LOGISTIC REGRESSION MODEL
# ============================================================

lr_model = Pipeline([

    ("preprocessor", preprocessor),

    ("model", LogisticRegression(max_iter=1000))

])

# Train Model

lr_model.fit(X_train, y_train)

# Predictions

lr_predictions = lr_model.predict(X_test)


# ============================================================
# 14. DECISION TREE CLASSIFIER
# ============================================================

dt_model = Pipeline([

    ("preprocessor", preprocessor),

    ("model", DecisionTreeClassifier(
        random_state=42,
        max_depth=5
    ))

])

# Train Model

dt_model.fit(X_train, y_train)

# Predictions

dt_predictions = dt_model.predict(X_test)


# ============================================================
# PART 3: MODEL EVALUATION
# ============================================================

# 15. Logistic Regression Accuracy

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

print("\n========== LOGISTIC REGRESSION ==========")

print("Accuracy:", lr_accuracy)


# 16. Decision Tree Accuracy

dt_accuracy = accuracy_score(
    y_test,
    dt_predictions
)

print("\n========== DECISION TREE ==========")

print("Accuracy:", dt_accuracy)


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

# Logistic Regression Confusion Matrix

lr_cm = confusion_matrix(
    y_test,
    lr_predictions
)

print("\nLogistic Regression Confusion Matrix:")

print(lr_cm)

ConfusionMatrixDisplay(
    confusion_matrix=lr_cm,
    display_labels=["Not Survived", "Survived"]
).plot(cmap="Blues")

plt.title("Logistic Regression Confusion Matrix")

plt.show()


# Decision Tree Confusion Matrix

dt_cm = confusion_matrix(
    y_test,
    dt_predictions
)

print("\nDecision Tree Confusion Matrix:")

print(dt_cm)

ConfusionMatrixDisplay(
    confusion_matrix=dt_cm,
    display_labels=["Not Survived", "Survived"]
).plot(cmap="Greens")

plt.title("Decision Tree Confusion Matrix")

plt.show()


# ===========================
# 18. ACCURACY COMPARISON
# ===========================
comparison = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree"
    ],

    "Accuracy": [
        lr_accuracy,
        dt_accuracy
    ]

})

print("\n========== MODEL COMPARISON ==========")

print(comparison)


# Accuracy Bar Chart

plt.figure(figsize=(8, 5))

sns.barplot(
    data=comparison,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy Score")

plt.ylim(0, 1)

plt.show()


# ============================================================
# 19. IDENTIFY BEST MODEL
# ============================================================

if lr_accuracy > dt_accuracy:

    print("\nLogistic Regression performs better.")

elif dt_accuracy > lr_accuracy:

    print("\nDecision Tree performs better.")

else:

    print("\nBoth models have equal accuracy.")
