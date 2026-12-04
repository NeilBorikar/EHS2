import pandas as pd
import matplotlib.pyplot as plt

data = {
    'Customer_ID': range(1, 21),

    'Income': [30000,45000,50000,35000,60000,
               40000,75000,55000,32000,80000,
               45000,70000,38000,90000,50000,
               65000,42000,100000,36000,58000],

    'Expenditure': [18000,22000,35000,28000,30000,
                    32000,40000,25000,26000,45000,
                    30000,38000,30000,50000,28000,
                    42000,35000,65000,29000,34000],

    'Transaction_Frequency': [12,18,25,20,15,30,22,16,28,35,
                              19,24,32,18,27,21,29,40,26,23],

    'Account_Balance': [25000,40000,18000,12000,55000,
                        15000,70000,45000,8000,60000,
                        20000,50000,10000,85000,30000,
                        18000,25000,90000,7000,35000],

    'Credit_Utilization': [35,45,75,82,40,78,30,55,88,65,
                           72,48,91,25,60,85,70,20,95,50],

    'Transaction_Amount': [2500,4200,8000,12000,3500,
                           15000,5000,6500,18000,22000,
                           7000,9500,25000,4500,11000,
                           16000,6000,30000,20000,8500]
}

df = pd.DataFrame(data)

df['Savings'] = df['Income'] - df['Expenditure']

df['Expense_Ratio'] = df['Expenditure'] / df['Income']

df['Savings_Ratio'] = df['Savings'] / df['Income']

df['Balance_Ratio'] = df['Account_Balance'] / df['Income']

df['Transaction_Ratio'] = df['Transaction_Amount'] / df['Income']

print("Financial Ratios:")
print(df[['Customer_ID', 'Savings', 'Expense_Ratio',
          'Savings_Ratio', 'Balance_Ratio',
          'Transaction_Ratio']].round(3))

plt.bar(df['Customer_ID'], df['Expense_Ratio'])
plt.xlabel("Customer ID")
plt.ylabel("Expense Ratio")
plt.title("Customer Expense Ratio")
plt.show()