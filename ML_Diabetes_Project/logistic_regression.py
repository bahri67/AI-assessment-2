"""
Logistic Regression model for diabetes prediction
Dataset: Pima Indians Diabetes Dataset (Kaggle)
AI assistance: Code structure and optimisation assisted by ChatGPT
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("diabetes.csv")

# Split features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Display results
print("Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
