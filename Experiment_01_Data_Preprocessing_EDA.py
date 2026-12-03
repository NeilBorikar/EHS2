import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df = pd.DataFrame({
    "CustomerID": range(1, 16),
    "Income": [42000, 55000, 38000, np.nan, 72000, 61000, 45000, 39000, 80000, 52000, 47000, 68000, 35000, 59000, 120000],
    "Expenditure": [18000, 25000, 16000, 22000, 30000, 27000, 19000, 17000, 35000, 23000, 21000, 29000, 15000, 26000, 98000],
    "Balance": [24000, 30000, 22000, 18000, 42000, 34000, 26000, 21000, 50000, 29000, 27000, 39000, 20000, 33000, 1500],
    "AccountType": ["Savings", "Current", "Savings", "Current", "Savings", "Current", "Savings", "Savings", "Current", "Savings", "Current", "Savings", "Savings", "Current", "Premium"],
    "TransactionFrequency": [12, 18, 9, 15, 22, 20, 13, 11, 26, 17, 14, 21, 8, 19, 90]
})
df.loc[4, "Expenditure"] = np.nan
df = pd.concat([df, df.iloc[[2]]], ignore_index=True)
print(df.head())
print(df.info())
print(df.describe(include="all"))
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
for c in df.select_dtypes(include=np.number):
    df[c] = df[c].fillna(df[c].median())
for c in df.select_dtypes(include="object"):
    df[c] = df[c].fillna(df[c].mode()[0])
numeric = ["Income", "Expenditure", "Balance", "TransactionFrequency"]
for c in numeric:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    df[c] = df[c].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
df = pd.get_dummies(df, columns=["AccountType"], drop_first=True)
df[numeric] = StandardScaler().fit_transform(df[numeric])
print(df.head())
print(df.corr(numeric_only=True))
sns.histplot(df["Income"], kde=True)
plt.show()
sns.boxplot(data=df[numeric])
plt.show()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()
df.to_csv("experiment1_cleaned_data.csv", index=False)
