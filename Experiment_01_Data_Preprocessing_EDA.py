import pandas as pd
import numpy as np

data = {
    'Customer_ID': [101,102,103,104,105,106,107,108,109,110],
    'Age': [25,32,45,np.nan,52,41,35,60,28,48],
    'Income': [30000,45000,np.nan,35000,70000,55000,40000,90000,np.nan,65000],
    'Account_Type': ['Savings','Current','Savings',np.nan,'Current',
                     'Savings','Current','Savings','Current','Savings'],
    'Transaction_Amount': [5000,7000,12000,6000,np.nan,15000,500000,9000,4000,11000]
}

df = pd.DataFrame(data)

print("Before Cleaning:")
print(df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Income'] = df['Income'].fillna(df['Income'].median())
df['Transaction_Amount'] = df['Transaction_Amount'].fillna(df['Transaction_Amount'].median())
df['Account_Type'] = df['Account_Type'].fillna(df['Account_Type'].mode()[0])

print("\nAfter Cleaning:")
print(df)

print("\nMissing Values:")
print(df.isnull().sum())