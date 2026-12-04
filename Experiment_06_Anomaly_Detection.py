import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# Dataset
data = pd.DataFrame({
    'Amount': [
        100,150,200,120,180,250,130,170,
        220,160,140,190,5000,6000,10000
    ],
    'Frequency': [
        2,3,2,1,3,4,2,3,4,2,1,3,15,18,25
    ]
})

# Feature scaling
scaler = StandardScaler()
X = scaler.fit_transform(data)

# Isolation Forest
iso = IsolationForest(
    contamination=0.2,
    random_state=42
)
data['Isolation_Forest'] = iso.fit_predict(X)

# One-Class SVM
svm = OneClassSVM(
    kernel='rbf',
    gamma='scale',
    nu=0.2
)
data['One_Class_SVM'] = svm.fit_predict(X)

# Convert results
# 1 = Normal, -1 = Anomaly
print(data)

print("\nIsolation Forest Anomalies:")
print(data[data['Isolation_Forest'] == -1])

print("\nOne-Class SVM Anomalies:")
print(data[data['One_Class_SVM'] == -1])

# Visualization
plt.scatter(
    data['Amount'],
    data['Frequency'],
    c=data['Isolation_Forest']
)

plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Frequency")
plt.title("Isolation Forest Anomaly Detection")
plt.show()

plt.scatter(
    data['Amount'],
    data['Frequency'],
    c=data['One_Class_SVM']
)

plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Frequency")
plt.title("One-Class SVM Anomaly Detection")
plt.show()