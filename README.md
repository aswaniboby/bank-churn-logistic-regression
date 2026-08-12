# 🏦 Bank Churn Prediction using Logistic Regression

## 📌 Project Overview

This project uses **Machine Learning and Logistic Regression** to predict whether a bank customer is likely to churn.

Customer churn refers to a customer leaving or discontinuing their relationship with the bank.

The project includes:

- Dataset inspection
- Summary statistics
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature scaling
- Logistic Regression model
- Model evaluation
- Confusion matrix
- Customer churn predictions
- Prediction CSV file

---

## 📊 Dataset

The dataset contains **600 customer records** and **8 columns**.

### Features

| Column | Description |
|---|---|
| `ID` | Unique customer identifier |
| `active_member` | Whether the customer is an active member |
| `credit_card` | Whether the customer has a credit card |
| `credit_score` | Customer credit score |
| `estimated_salary` | Estimated customer salary |
| `products_number` | Number of bank products owned |
| `tenure` | Number of years the customer has been with the bank |
| `churn` | Target variable indicating whether the customer churned |

### Target Variable

The target variable is:

`churn`

- `0` → Customer did not churn
- `1` → Customer churned

The dataset contains:

- **300 non-churned customers**
- **300 churned customers**

Therefore, the target variable is perfectly balanced:

- **50% No Churn**
- **50% Churn**

---

## 📈 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset and identify important patterns.

### 1. Customer Churn Distribution

The dataset contains an equal number of churned and non-churned customers.

![Churn Distribution](churn_distribution.png)

### 2. Credit Score vs Customer Churn

A box plot was used to compare the distribution of credit scores between churned and non-churned customers.

![Credit Score vs Churn](credit_score_vs_churn.png)

### 3. Correlation Heatmap

A correlation heatmap was created to understand the relationships between the numerical variables and the target variable.

![Correlation Heatmap](correlation_heatmap.png)

---

## 🧮 Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for **binary classification problems**.

In this project, it is used to predict two possible outcomes:

- `0` → No churn
- `1` → Churn

### Basic Equation

Logistic Regression first calculates a linear combination:

z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ

The result is then passed through the **sigmoid function**:

P(y = 1) = 1 / (1 + e⁻ᶻ)

The sigmoid function produces a probability between 0 and 1.

For example:

- Probability ≥ 0.5 → Churn (`1`)
- Probability < 0.5 → No Churn (`0`)

---

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

1. The dataset was loaded using Pandas.
2. The `ID` column was removed because it is only an identifier.
3. The `churn` column was separated as the target variable.
4. The data was divided into training and testing sets.
5. 80% of the data was used for training.
6. 20% of the data was used for testing.
7. `StandardScaler` was used for feature scaling.

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 480 |
| Testing | 120 |

---

## 🤖 Model

The machine learning model used is:

**Logistic Regression**

The model was trained using the scaled training data.

---

## 📊 Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Results

| Metric | Score |
|---|---:|
| Accuracy | **70.83%** |
| Precision | **66.23%** |
| Recall | **85.00%** |
| F1-score | **74.45%** |

---

## 📌 Interpretation of Evaluation Metrics

### Accuracy — 70.83%

The model correctly classified approximately **70.83% of all test customers**.

Out of 120 test samples, the model correctly classified:

**85 customers.**

---

### Precision — 66.23%

Precision indicates how many customers predicted as churners actually churned.

The model achieved a precision of **66.23%**.

This means that some customers predicted as likely to churn were actually non-churners.

---

### Recall — 85.00%

Recall indicates how many of the customers who actually churned were correctly identified by the model.

The model achieved a recall of **85%**.

It correctly identified:

**51 out of 60 actual churners.**

This is an important result for a bank churn prediction problem because identifying customers who may leave can help the bank take customer-retention actions.

---

### F1-score — 74.45%

The F1-score provides a balance between precision and recall.

The model achieved an F1-score of **74.45%**, indicating a reasonable balance between identifying churners and avoiding incorrect churn predictions.

---

## 🧮 Confusion Matrix

The confusion matrix obtained from the model is:

```text
                Predicted
                0     1

Actual 0       34    26
Actual 1        9    51