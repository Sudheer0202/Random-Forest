
# Random Forest Classification

# Step 1: Import libraries
import matplotlib
matplotlib.use('TkAgg')

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Step 5: Train model
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Check accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Step 8: Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 9: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Step 10: Predict new sample
prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])

print("\nNew Sample Prediction:")
print(iris.target_names[prediction[0]])

# Step 11: Feature Importance Graph
plt.figure(figsize=(8, 5))

plt.bar(iris.feature_names, model.feature_importances_)

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
