import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ==========================================
# 1. Load the dataset
# ==========================================

df = pd.read_csv("dataset.csv")


# ==========================================
# 2. Separate features and target
# ==========================================

X = df.drop(columns=["ID", "churn"])
y = df["churn"]

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nFeature shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)


# ==========================================
# 3. Split data into training and testing
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)

print("\nTraining target shape:")
print(y_train.shape)

print("\nTesting target shape:")
print(y_test.shape)


# ==========================================
# 4. Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")


# ==========================================
# 5. Create and train Logistic Regression
# ==========================================

model = LogisticRegression()

model.fit(X_train_scaled, y_train)

print("\nLogistic Regression model trained successfully!")

# ==========================================
# 6. Make predictions
# ==========================================

y_pred = model.predict(X_test_scaled)

print("\nPredictions:")
print(y_pred[:20])

# ==========================================
# 7. Evaluate the model
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Display metrics
print("\nModel Evaluation")
print("----------------")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ==========================================
# 8. Plot Confusion Matrix
# ==========================================

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()

# ==========================================
# 9. Save predictions to CSV
# ==========================================

predictions = pd.DataFrame({
    "ID": df.loc[X_test.index, "ID"],
    "actual_churn": y_test,
    "predicted_churn": y_pred
})

predictions.to_csv("predictions.csv", index=False)

print("\nPredictions saved to predictions.csv")