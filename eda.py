import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("dataset.csv")

# ==========================================
# 1. Churn Distribution
# ==========================================

print("Churn counts:")
print(df["churn"].value_counts())

print("\nChurn percentages:")
print(df["churn"].value_counts(normalize=True) * 100)

plt.figure(figsize=(6, 4))

sns.countplot(x="churn", data=df)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("churn_distribution.png")
plt.show()


# ==========================================
# 2. Credit Score vs Churn
# ==========================================

plt.figure(figsize=(7, 5))

sns.boxplot(x="churn", y="credit_score", data=df)

plt.title("Credit Score vs Customer Churn")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Credit Score")

plt.tight_layout()
plt.savefig("credit_score_vs_churn.png")
plt.show()


# ==========================================
# 3. Correlation Heatmap
# ==========================================

plt.figure(figsize=(10, 7))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()