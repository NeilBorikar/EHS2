import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score,
    roc_auc_score, accuracy_score
)
from imblearn.over_sampling import SMOTE

# Dataset
X = np.array([
    [100,2], [250,3], [80,1], [500,5], [120,2],
    [900,8], [150,2], [300,4], [700,7], [200,3],
    [1000,9], [180,2], [400,4], [600,6], [50,1],
    [850,8], [130,2], [350,3], [950,9], [220,2]
])

# 0 = Normal, 1 = Fraud
y = np.array([
    0,0,0,0,0,1,0,0,0,0,
    1,0,0,0,0,1,0,0,0,1
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25,
    random_state=42, stratify=y
)

# Apply SMOTE only to training data
smote = SMOTE(random_state=42, k_neighbors=2)
X_train, y_train = smote.fit_resample(X_train, y_train)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraud"]
).plot()

plt.title("Fraud Detection Confusion Matrix")
plt.show()