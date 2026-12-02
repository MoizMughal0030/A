
# ==========================================
# LAB 10 - EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt



# ==========================================
# 2. Load Student Performance Dataset
# ==========================================

df_mat = pd.read_csv('student-mat.csv', sep=';')
df_por = pd.read_csv('student-por.csv', sep=';')

print("Datasets Loaded Successfully!")


# ==========================================
# 3. Display Dataset
# ==========================================

print("\nMathematics Dataset:")
print(df_mat.head())

print("\nPortuguese Dataset:")
print(df_por.head())


# ==========================================
# 4. Dataset Shape
# ==========================================

print("\nMathematics Shape:", df_mat.shape)
print("Portuguese Shape:", df_por.shape)


# ==========================================
# 5. Dataset Columns
# ==========================================

print("\nColumns:")
print(df_mat.columns.tolist())


# ==========================================
# 6. Dataset Information
# ==========================================

print("\nDataset Information:")
df_mat.info()

print("\nTotal Students:", len(df_mat))
print("Total Features:", len(df_mat.columns))
print("Total Elements:", df_mat.size)


# ==========================================
# 7. Statistical Summary
# ==========================================

print("\nStatistical Summary:")
print(df_mat.describe())


# ==========================================
# 8. Check Missing Values
# ==========================================

print("\nMissing Values:")
print(df_mat.isna().sum())


# ==========================================
# 9. Check Duplicate Records
# ==========================================

print("\nDuplicate Records:")
print(df_mat.duplicated().sum())


# ==========================================
# 10. Data Visualization
# ==========================================

# Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x='school', data=df_por)
plt.title('Comparison of Schools')
plt.xlabel('School')
plt.ylabel('Count')
plt.show()


# Bar Plot - Average Scores by Gender
df_por.groupby('sex')[['G1', 'G2', 'G3']].mean().plot(
    kind='barh',
    figsize=(10, 6)
)

plt.title("Average Scores by Gender")
plt.xlabel("Average Marks")
plt.show()


# ==========================================
# 11. Titanic Dataset EDA
# ==========================================

df = sns.load_dataset("titanic")

print("\nTitanic Dataset:")
print(df.head())

print("\nTitanic Dataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 12. Drop Missing Values
# ==========================================

df_cleaned = df.dropna()

print("\nShape After Dropping Missing Values:")
print(df_cleaned.shape)


# ==========================================
# 13. Fill Missing Values
# ==========================================

df['age'] = df['age'].fillna(df['age'].mean())

df['embarked'] = df['embarked'].fillna(
    df['embarked'].mode()[0]
)

df['deck'] = df['deck'].fillna('Unknown')

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# ==========================================
# 14. Histogram
# ==========================================

df[['age', 'fare']].hist(
    bins=20,
    figsize=(8, 4)
)

plt.suptitle("Age and Fare Distribution")
plt.show()


# ==========================================
# 15. Scatter Plot
# ==========================================

data = pd.DataFrame({
    'x': [1, 2, 3, 4, 5],
    'y': [2, 4, 6, 8, 10]
})

sns.scatterplot(x='x', y='y', data=data)

plt.title("Seaborn Scatter Plot")
plt.show()


# ==========================================
# 16. Pair Plot
# ==========================================

iris = sns.load_dataset("iris")

sns.pairplot(iris, hue="species")
plt.show()


# ==========================================
# 17. Bar Chart
# ==========================================

categories = ["A", "B", "C", "D"]
values = [10, 20, 15, 30]

plt.bar(categories, values, color='green')

plt.xlabel("Categories")
plt.ylabel("Values")
plt.title("Bar Chart Example")

plt.show()


# ==========================================
# 18. Line Plot
# ==========================================

plt.plot(
    [1, 2, 3, 4],
    [10, 20, 25, 30]
)

plt.title("Sample Line Plot")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")

plt.show()


# ==========================================
# 19. Read and Write CSV
# ==========================================

# Read CSV
df_csv = pd.read_csv('student-mat.csv', sep=';')

# Write CSV
df_csv.to_csv('output.csv', index=False)

print("\nCSV File Saved Successfully!")

# ==========================================
# END OF EDA
# ==========================================
