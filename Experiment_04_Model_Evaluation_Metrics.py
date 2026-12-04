import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay

# Step 1: Input dataset
X = np.array([
    [25000,600], [30000,650], [35000,620],
    [40000,700], [45000,680], [50000,720],
    [55000,690], [60000,750], [65000,730],
    [70000,780], [75000,760], [80000,800]
])

loan_amount = np.array([
    10000,12000,15000,18000,20000,23000,
    25000,28000,30000,33000,35000,38000
])

default = np.array([1,1,1,0,1,0,0,0,1,0,0,0])

# REGRESSION EVALUATION

# Step 3: Split regression data
X_train, X_test, y_train, y_test = train_test_split(
    X, loan_amount, test_size=0.33, random_state=42
)

# Step 4: Create regression models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42)
}

rmse_values = []
mae_values = []

# Step 5: Train and evaluate regression models
for name, model in models.items():

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)

    rmse_values.append(rmse)
    mae_values.append(mae)

    print("\n", name)
    print("RMSE:", rmse)
    print("MAE:", mae)

# Step 6: Visualize regression errors
plt.bar(models.keys(), rmse_values)
plt.ylabel("RMSE")
plt.title("Regression Model Comparison")
plt.show()

# CLASSIFICATION EVALUATION

# Step 7: Split classification data
X_train, X_test, y_train, y_test = train_test_split(
    X, default, test_size=0.33,
    random_state=42, stratify=default
)

# Step 8: Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 9: Prediction
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

# Step 10: Calculate metrics
print("\nClassification Results")

print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred, zero_division=0))
print("Recall:", recall_score(y_test, pred, zero_division=0))
print("F1 Score:", f1_score(y_test, pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, prob))

# Step 11: Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, cmap='Blues'
)

plt.title("Classification Confusion Matrix")
plt.show()