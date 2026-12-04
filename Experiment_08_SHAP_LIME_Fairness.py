# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Step 2: Create dataset
data = pd.DataFrame({
    'Income': [25000,60000,35000,80000,45000,90000,
               30000,70000,55000,40000,85000,32000],
    'CreditScore': [580,750,620,800,680,820,590,770,710,610,790,600],
    'LoanAmount': [200000,300000,250000,350000,200000,400000,
                   220000,320000,280000,180000,360000,210000],
    'Gender': ['F','M','F','M','F','M','F','M','F','M','F','M'],
    'LoanApproved': [0,1,0,1,1,1,0,1,1,0,1,0]
})

# Step 3: Convert Gender into numbers
data['Gender'] = data['Gender'].map({'F': 0, 'M': 1})

# Step 4: Separate input and output
X = data.drop('LoanApproved', axis=1)
y = data['LoanApproved']

# Step 5: Train Logistic Regression model
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X, y)

# Step 6: Predict loan approval
data['Predicted'] = model.predict(X)
print("Predictions:")
print(data[['LoanApproved', 'Predicted']])

# Step 7: Fairness analysis
approval = data.groupby('Gender')['LoanApproved'].mean() * 100
print("\nGender-wise Approval Rate:")
print(approval)

# Step 8: Display fairness graph
approval.plot(kind='bar', title='Gender-wise Loan Approval Rate')
plt.ylabel("Approval Rate (%)")
plt.show()

# Step 9: SHAP explanation
import shap

scaled_X = model.named_steps['standardscaler'].transform(X)
explainer = shap.Explainer(model.named_steps['logisticregression'], scaled_X)
shap_values = explainer(scaled_X)
shap.plots.bar(shap_values)

# Step 10: LIME explanation
from lime.lime_tabular import LimeTabularExplainer

lime = LimeTabularExplainer(
    scaled_X,
    feature_names=X.columns.tolist(),
    class_names=['Rejected', 'Approved'],
    mode='classification'
)

explanation = lime.explain_instance(
    scaled_X[0],
    model.predict_proba,
    num_features=4
)

explanation.as_pyplot_figure()
plt.show()