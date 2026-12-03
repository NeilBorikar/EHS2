import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay, confusion_matrix

rng = np.random.default_rng(42)
X = pd.DataFrame({"Income": rng.integers(25000, 100000, 60), "CreditScore": rng.integers(500, 850, 60)})
loan_amount = 4.2 * X["Income"] + 180 * X["CreditScore"] + rng.normal(0, 25000, 60)
prob = 1 / (1 + np.exp((X["CreditScore"] - 650) / 45))
default = rng.binomial(1, prob)
Xtr, Xte, ytr, yte = train_test_split(X, loan_amount, test_size=0.25, random_state=42)
regressors = {"Linear Regression": LinearRegression(), "Decision Tree Regressor": DecisionTreeRegressor(max_depth=4, random_state=42), "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)}
reg_results = []
for name, model in regressors.items():
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    reg_results.append({"Model": name, "MAE": mean_absolute_error(yte, pred), "RMSE": np.sqrt(mean_squared_error(yte, pred))})
print("Regression metrics")
print(pd.DataFrame(reg_results))
Xtr, Xte, ytr, yte = train_test_split(X, default, test_size=0.25, random_state=42, stratify=default)
classifiers = {"Logistic Regression": LogisticRegression(max_iter=1000), "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)}
class_results = []
plt.figure(figsize=(7, 5))
for name, model in classifiers.items():
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    score = model.predict_proba(Xte)[:, 1]
    class_results.append({"Model": name, "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred, zero_division=0), "Recall": recall_score(yte, pred, zero_division=0), "F1": f1_score(yte, pred, zero_division=0), "ROC-AUC": roc_auc_score(yte, score)})
    print(name, confusion_matrix(yte, pred))
    RocCurveDisplay.from_predictions(yte, score, name=name)
print("Classification metrics")
print(pd.DataFrame(class_results))
plt.show()
