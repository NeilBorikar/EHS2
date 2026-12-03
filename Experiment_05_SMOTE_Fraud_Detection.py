import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE

X = np.array([[100,2],[250,3],[80,1],[500,5],[120,2],[900,8],[150,2],[300,4],[700,7],[200,3],[1000,9],[180,2],[400,4],[600,6],[50,1],[850,8],[130,2],[350,3],[950,9],[220,2]])
y = np.array([0,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1,0,0,1,0])
print("Original classes:", np.bincount(y))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
smote = SMOTE(random_state=42, k_neighbors=2)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)
print("Classes after SMOTE:", np.bincount(y_balanced))
model = LogisticRegression(random_state=42)
model.fit(X_balanced, y_balanced)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print("Precision:", precision_score(y_test, pred, zero_division=0))
print("Recall:", recall_score(y_test, pred, zero_division=0))
print("F1:", f1_score(y_test, pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, prob))
