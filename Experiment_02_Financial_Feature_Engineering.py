import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "CustomerID": range(1, 16),
    "Income": [42000, 55000, 38000, 46000, 72000, 61000, 45000, 39000, 80000, 52000, 47000, 68000, 35000, 59000, 63000],
    "Expenditure": [18000, 25000, 16000, 22000, 30000, 27000, 19000, 17000, 35000, 23000, 21000, 29000, 15000, 26000, 33000],
    "Transaction": [1200, 2500, 900, 1800, 4200, 3200, 1300, 1100, 5200, 1700, 1400, 3900, 800, 2900, 6100],
    "Balance": [24000, 30000, 22000, 18000, 42000, 34000, 26000, 21000, 50000, 29000, 27000, 39000, 20000, 33000, 12000],
    "CreditUtilization": [0.35, 0.60, 0.25, 0.55, 0.40, 0.72, 0.45, 0.30, 0.65, 0.50, 0.42, 0.58, 0.20, 0.67, 0.91]
})
df["ExpenditureIncomeRatio"] = df["Expenditure"] / df["Income"]
df["BalanceIncomeRatio"] = df["Balance"] / df["Income"]
df["TransactionIncomeRatio"] = df["Transaction"] / df["Income"]
df["RollingTransactionMean"] = df["Transaction"].rolling(3).mean()
df["RollingTransactionStd"] = df["Transaction"].rolling(3).std()
df["TransactionLag1"] = df["Transaction"].shift(1)
df["HighCreditFlag"] = (df["CreditUtilization"] > 0.70).astype(int)
df["HighExpenditureFlag"] = (df["ExpenditureIncomeRatio"] > 0.60).astype(int)
df["LowBalanceFlag"] = (df["BalanceIncomeRatio"] < 0.20).astype(int)
df["LargeTransactionFlag"] = (df["Transaction"] > df["Transaction"].quantile(0.75)).astype(int)
print(df)
print(df.corr(numeric_only=True))
df[["Transaction", "RollingTransactionMean"]].plot(figsize=(9, 5))
plt.show()
df[["HighCreditFlag", "HighExpenditureFlag", "LowBalanceFlag", "LargeTransactionFlag"]].sum().plot(kind="bar")
plt.show()
df.to_csv("experiment2_engineered_features.csv", index=False)
