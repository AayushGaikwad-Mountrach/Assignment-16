import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from google.colab import files 
uploaded = files.upload()

df = pd.read_csv("insurance.csv")
df.head(10)

print(df.shape)
df.info()
print(df.describe())

print(df.isnull().sum())

print(df.select_dtypes(include=['int64','float64']).columns)
print(df.select_dtypes(include=['object']).columns)

sns.histplot(df["age"],kde=True)
plt.show()

sns.histplot(df["bmi"],kde=True)
sns.histplot(df["children"],kde=True)
sns.histplot(df["expenses"],kde=True)

sns.countplot(x="sex",data=df)
plt.show()
sns.countplot(x="smoker",data=df)
sns.countplot(x="region",data=df)

sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
plt.show()

print(df["expenses"].mean())
print(df["expenses"].max())
print(df["expenses"].min())
print(df.groupby("smoker")["expenses"].mean())

sns.barplot(x="smoker",y="expenses",data=df)
plt.show()
sns.barplot(x="region",y="expenses",data=df)
plt.show()

print("Average Age:", df["age"].mean())
print("Average BMI:", df["bmi"].mean())
print(df["region"].value_counts())