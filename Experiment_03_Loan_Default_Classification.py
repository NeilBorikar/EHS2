import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

df = pd.DataFrame({
    "Income": [25000,60000,35000,80000,45000,90000,30000,70000,55000,40000,85000,32000,48000,67000,29000,76000,52000,41000,94000,36000,63000,44000,71000,33000],
    "CreditScore": [580,750,620,800,680,820,590,770,710,610,790,600,650,730,560,780,690,640,830,610,720,660,760,570],
    "LoanAmount": [200000,300000,250000,350000,200000,400000,220000,320000,280000,180000,360000,210000,240000,310000,190000,330000,260000,230000,420000,205000,290000,245000,340000,195000],
    "Default": [1,0,1,0,0,0,1,0,0,1,0,1,0,0,1,0,0,1,0,1,0,0,0,1]
})
X, y = df[["Income", "CreditScore", "LoanAmount"]], df["Default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred, zero_division=0), "Recall": recall_score(y_test, pred, zero_division=0), "F1": f1_score(y_test, pred, zero_division=0)})
    print(name, confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))
result_df = pd.DataFrame(results)
print(result_df)
result_df.set_index("Model").plot(kind="bar", ylim=(0, 1.05), figsize=(10, 5))
plt.show()
