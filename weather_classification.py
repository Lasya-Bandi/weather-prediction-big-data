import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

Load Seattle weather dataset

data = pd.read_csv("seattle-weather.csv")

# Exploratory Data Analysis

print("Dataset shape:", data.shape)
print("Weather classes:", data["weather"].unique())
for col in ["precipitation", "temp_max", "temp_min", "wind"]:
data.hist(column=col, bins=10)
plt.title(f"Distribution of {col}")
plt.show()

# Preprocessing: drop date and encode target labels

data1 = data.drop(labels=["date"], axis=1)
data2 = data1.copy()
le = LabelEncoder()
data2["weather"] = le.fit_transform(data1["weather"])
print("Label mapping:", dict(zip(range(len(le.classes_)), le.classes_)))

# Feature standardization

scaler = StandardScaler()
num_cols = ["precipitation", "temp_max", "temp_min", "wind"]
data3 = data2.copy()
data3[num_cols] = scaler.fit_transform(data2[num_cols])

# 80:20 Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
data3.drop(labels=["weather"], axis=1),
data3["weather"],
test_size=0.2,
random_state=42,
)

# Model 1: Logistic Regression

lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")

# Model 2: Decision Tree Classifier (Gini)

clf_gini = DecisionTreeClassifier(
criterion="gini", random_state=100, max_depth=3, min_samples_leaf=5
)
clf_gini.fit(X_train, y_train)
y_pred_gini = clf_gini.predict(X_test)
print(f"Decision Tree Accuracy: {accuracy_score(y_test, y_pred_gini):.4f}")
