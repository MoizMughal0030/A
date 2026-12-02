import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


df_mat = pd.read_excel('/content/student-mat.xlsx')
df_por = pd.read_excel('/content/student-por.xlsx')


df_mat.head()


df_por.head()


df_mat.shape


df_por.shape


# Install dependency in terminal if needed: pip install python-docx
from docx import Document

# Load the document
doc = Document("/content/student.docx")

# Read and print paragraphs
for para in doc.paragraphs:
    print(para.text)


df_por.isna().sum()


df_mat.isna().sum()


df_por.duplicated().sum()


df_mat.duplicated().sum()


# Check Null and Dtypes
df_mat.info()


df_mat.nunique()


df_mat.describe()


df_por.describe()


df_por.head()


for column in df_por.columns:
    print(f"Categories in {column} variable:     ",end=" " )
    print(df_por[column].unique())


# define numerical & categorical columns
numeric_features = [feature for feature in df_mat.columns if df_mat[feature].dtype != 'O']
categorical_features = [feature for feature in df_mat.columns if df_mat[feature].dtype == 'O']

# print columns
print('We have {} numerical features : {}'.format(len(numeric_features), numeric_features))
print('\nWe have {} categorical features : {}'.format(len(categorical_features), categorical_features))


df_por['total score'] = df_por['G1'] + df_por['G2']
df_por['average'] = df_por['total score']/2
df_por.head()


from sklearn.metrics import mutual_info_score
# function that computes the mutual infomation score between a categorical serie and the column Churn
def compute_mutual_information(categorical_serie):
    return mutual_info_score(categorical_serie, df_por.G3)

# select categorial variables excluding the response variable
categorical_variables = df_por.select_dtypes(include=object)

# compute the mutual information score between each categorical variable and the target
feature_importance = categorical_variables.apply(compute_mutual_information).sort_values(ascending=False)

# visualize feature importance
print(feature_importance)


fig, axs = plt.subplots(1, 2, figsize=(15, 7))
plt.subplot(121)
sns.histplot(data=df_por,x='average',bins=30,kde=True,color='g')
plt.subplot(122)
sns.histplot(data=df_por,x='average',kde=True,hue='sex')
plt.show()


fig, axs = plt.subplots(1, 2, figsize=(15, 7))
plt.subplot(121)
sns.histplot(data=df_por,x='total score',bins=30,kde=True,color='g')
plt.subplot(122)
sns.histplot(data=df_por,x='total score',kde=True,hue='sex')
plt.show()


plt.subplots(1,3,figsize=(25,6))
plt.subplot(141)
ax =sns.histplot(data=df_por,x='average',kde=True,hue='studytime')
plt.subplot(142)
ax =sns.histplot(data=df_por[df_por.sex=='M'],x='average',kde=True,hue='studytime')
plt.subplot(143)
ax =sns.histplot(data=df_por[df_por.sex=='F'],x='average',kde=True,hue='studytime')
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(25,6))

# Overall distribution
plt.subplot(131)
sns.histplot(data=df_por, x='G3', kde=True)
plt.title("Overall Final Grade Distribution (G3)")

# Female students
plt.subplot(132)
sns.histplot(data=df_por[df_por['sex']=='F'], x='G3', kde=True)
plt.title("Female Students G3 Distribution")

# Male students
plt.subplot(133)
sns.histplot(data=df_por[df_por['sex']=='M'], x='G3', kde=True)
plt.title("Male Students G3 Distribution")

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(18,8))

# G1
plt.subplot(1, 3, 1)
plt.title('G1 SCORES')
sns.violinplot(y='G1', data=df_por, linewidth=3)

# G2
plt.subplot(1, 3, 2)
plt.title('G2 SCORES')
sns.violinplot(y='G2', data=df_por, linewidth=3)

# G3
plt.subplot(1, 3, 3)
plt.title('G3 SCORES')
sns.violinplot(y='G3', data=df_por, linewidth=3)

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = (30, 12)

# 1. Gender (sex)
plt.subplot(1, 3, 1)
size = df_por['sex'].value_counts()
labels = size.index
plt.pie(size, labels=labels, autopct='%1.2f%%')
plt.title('Gender (Sex)', fontsize=20)
plt.axis('off')

# 2. School
plt.subplot(1, 3, 2)
size = df_por['school'].value_counts()
labels = size.index
plt.pie(size, labels=labels, autopct='%1.2f%%')
plt.title('School', fontsize=20)
plt.axis('off')

# 3. Address (Urban/Rural)
plt.subplot(1, 3, 3)
size = df_por['address'].value_counts()
labels = size.index
plt.pie(size, labels=labels, autopct='%1.2f%%')
plt.title('Address', fontsize=20)
plt.axis('off')

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

f, ax = plt.subplots(1, 2, figsize=(20, 10))

# Countplot
sns.countplot(x='sex', data=df_por, palette='bright', ax=ax[0], saturation=0.95)

for container in ax[0].containers:
    ax[0].bar_label(container, color='black', size=14)

ax[0].set_title("Gender Count")

# Pie chart
size = df_por['sex'].value_counts()
ax[1].pie(size, labels=size.index, explode=[0, 0.1],
          autopct='%1.1f%%', shadow=True)

ax[1].set_title("Gender Distribution")

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

f, ax = plt.subplots(1, 2, figsize=(20, 10))

# Countplot
sns.countplot(x='sex', data=df_por, palette='bright', ax=ax[0], saturation=0.95)

for container in ax[0].containers:
    ax[0].bar_label(container, color='black', size=14)

ax[0].set_title("Gender Count")

# Pie chart
size = df_por['sex'].value_counts()
ax[1].pie(size, labels=size.index, explode=[0, 0.1],
          autopct='%1.1f%%', shadow=True)

ax[1].set_title("Gender Distribution")

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

Group_data2 = df_por.groupby('sex')

f, ax = plt.subplots(1, 3, figsize=(20, 8))

# G1
sns.barplot(x=Group_data2['G1'].mean().index,
            y=Group_data2['G1'].mean().values,
            palette='mako', ax=ax[0])

ax[0].set_title('G1 Score', color='#005ce6', size=20)

for container in ax[0].containers:
    ax[0].bar_label(container, color='black', size=12)


# G2
sns.barplot(x=Group_data2['G2'].mean().index,
            y=Group_data2['G2'].mean().values,
            palette='flare', ax=ax[1])

ax[1].set_title('G2 Score', color='#005ce6', size=20)

for container in ax[1].containers:
    ax[1].bar_label(container, color='black', size=12)


# G3
sns.barplot(x=Group_data2['G3'].mean().index,
            y=Group_data2['G3'].mean().values,
            palette='coolwarm', ax=ax[2])

ax[2].set_title('G3 Score', color='#005ce6', size=20)

for container in ax[2].containers:
    ax[2].bar_label(container, color='black', size=12)

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['figure.figsize'] = (15, 9)
plt.style.use('fivethirtyeight')

sns.countplot(x='school', data=df_por, palette='Blues')

plt.title('Comparison of Schools', fontweight=30, fontsize=20)
plt.xlabel('School')
plt.ylabel('Count')

plt.show()


df_por.groupby('sex')[['G1','G2','G3']].mean().plot(
    kind='barh',
    figsize=(10,10)
)

plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
plt.title("Average Scores by Gender")
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['figure.figsize'] = (15, 9)
plt.style.use('seaborn-v0_8-talk')

sns.countplot(x='studytime', data=df_por, palette='PuBu')

plt.title('Comparison of Study Time', fontweight=30, fontsize=20)
plt.xlabel('Study Time')
plt.ylabel('Count')

plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

f, ax = plt.subplots(1, 2, figsize=(20, 8))

# 1st plot: studytime vs sex
sns.countplot(x='studytime', data=df_por,
              hue='sex', palette='bright',
              saturation=0.95, ax=ax[0])

ax[0].set_title('Study Time vs Gender', color='black', size=25)

for container in ax[0].containers:
    ax[0].bar_label(container, color='black', size=12)


# 2nd plot: failures vs sex
sns.countplot(x='failures', data=df_por,
              hue='sex', palette='bright',
              saturation=0.95, ax=ax[1])

ax[1].set_title('Failures vs Gender', color='black', size=25)

for container in ax[1].containers:
    ax[1].bar_label(container, color='black', size=12)

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12, 10))

# G1
plt.subplot(2,2,1)
sns.barplot(x='studytime', y='G1', hue='sex', data=df_por)
plt.title("G1 vs Studytime")

# G2
plt.subplot(2,2,2)
sns.barplot(x='studytime', y='G2', hue='sex', data=df_por)
plt.title("G2 vs Studytime")

# G3
plt.subplot(2,2,3)
sns.barplot(x='studytime', y='G3', hue='sex', data=df_por)
plt.title("G3 vs Studytime")

plt.tight_layout()
plt.show()
