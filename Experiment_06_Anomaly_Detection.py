import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

df = pd.DataFrame({"Amount": [100,120,150,110,130,140,160,180,200,170,150,190,120,5000,6000], "Frequency": [2,3,2,3,4,3,4,4,5,3,2,4,3,30,40]})
X = StandardScaler().fit_transform(df)
isolation = IsolationForest(contamination=0.15, random_state=42)
svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.15)
df["Isolation_Forest"] = isolation.fit_predict(X)
df["OneClass_SVM"] = svm.fit_predict(X)
print(df)
print(df["Isolation_Forest"].value_counts())
print(df["OneClass_SVM"].value_counts())
print("Flagged transactions:\n", df[(df["Isolation_Forest"] == -1) | (df["OneClass_SVM"] == -1)])
plt.scatter(df["Amount"], df["Frequency"], c=df["Isolation_Forest"])
plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Frequency")
plt.title("Isolation Forest Anomaly Detection")
plt.show()
plt.scatter(df["Amount"], df["Frequency"], c=df["OneClass_SVM"])
plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Frequency")
plt.title("One-Class SVM Anomaly Detection")
plt.show()
