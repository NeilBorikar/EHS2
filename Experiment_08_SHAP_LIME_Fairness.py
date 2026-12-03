import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

rng = np.random.default_rng(42)
n = 80
income = rng.integers(25000, 100000, n)
credit = rng.integers(500, 850, n)
loan = rng.integers(100000, 450000, n)
gender = rng.choice(["F", "M"], n)
p = 1 / (1 + np.exp(-((credit - 650) / 45 + (income - 55000) / 25000 - (loan - 250000) / 150000)))
approved = rng.binomial(1, p)
df = pd.DataFrame({"Income": income, "CreditScore": credit, "LoanAmount": loan, "Gender": gender, "LoanApproved": approved})
X = df[["Income", "CreditScore", "LoanAmount"]]
y = df["LoanApproved"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
import shap
explainer = shap.TreeExplainer(model)
values = explainer.shap_values(X_test)
if isinstance(values, list):
    values = values[1]
elif getattr(values, "ndim", 0) == 3:
    values = values[:, :, 1]
shap.summary_plot(values, X_test)
df["Predicted"] = model.predict(X)
fairness = df.groupby("Gender").agg(Predicted_Approval_Rate=("Predicted", "mean"), Actual_Approval_Rate=("LoanApproved", "mean"), Sample_Count=("LoanApproved", "size"))
print(fairness)
fairness[["Predicted_Approval_Rate", "Actual_Approval_Rate"]].plot(kind="bar", ylim=(0, 1), figsize=(8, 5))
plt.title("Approval Rates by Gender")
plt.show()
try:
    from lime.lime_tabular import LimeTabularExplainer
    lime = LimeTabularExplainer(X_train.to_numpy(), feature_names=X_train.columns.tolist(), class_names=["Rejected", "Approved"], mode="classification")
    explanation = lime.explain_instance(X_test.iloc[0].to_numpy(), model.predict_proba, num_features=3)
    print(explanation.as_list())
except ImportError:
    print("Install LIME using pip install lime")
