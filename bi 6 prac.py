
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Example simulated dataset
data = {
    "Age": [25, 45, 35, 50, 23, 40, 30, 60, 27, 55],
    "Income": [30000, 80000, 50000, 90000, 25000, 70000, 45000, 100000, 32000, 85000],
    "Purchased": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Define features and target
X = df[['Age', 'Income']]
y = df['Purchased']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df['Age'],
    y=df['Income'],
    hue=df['Purchased'],
    palette='coolwarm'
)

plt.title("Logistic Regression Dataset Scatter Plot")
plt.xlabel("Age")
plt.ylabel("Income")
plt.show()
