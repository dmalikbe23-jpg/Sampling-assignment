# Sampling Techniques on Imbalanced Credit Card Dataset

## Objective
The objective of this assignment is to study the importance of sampling techniques in handling highly imbalanced datasets and to analyze how different sampling strategies affect the accuracy of various machine learning models.

---

## Dataset Description
- Dataset: Credit Card Fraud Detection Dataset  
- Nature: Highly imbalanced  
- Target Variable:
  - Class 0 → Non-fraudulent transactions (majority class)
  - Class 1 → Fraudulent transactions (minority class)

Imbalanced datasets can bias machine learning models toward the majority class, making sampling techniques essential for fair model evaluation.

---

## Sampling Techniques Used

| Sampling ID | Technique |
|------------|----------|
| Sampling1 | Random Under Sampling |
| Sampling2 | Random Over Sampling |
| Sampling3 | SMOTE |
| Sampling4 | NearMiss |
| Sampling5 | SMOTE (k = 3) |

---

## Machine Learning Models Used

| Model ID | Algorithm |
|--------|----------|
| M1 | Logistic Regression |
| M2 | Decision Tree |
| M3 | Random Forest |
| M4 | Support Vector Machine |
| M5 | Naive Bayes |

---

## Accuracy Results

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|------|----------|----------|----------|----------|----------|
| M1 | 33.33 | 91.70 | 91.70 | 100.00 | 91.70 |
| M2 | 66.67 | 98.91 | 97.38 | 33.33 | 98.03 |
| M3 | 33.33 | 100.00 | 99.34 | 83.33 | 98.69 |
| M4 | 16.67 | 96.51 | 96.94 | 16.67 | 97.16 |
| M5 | 50.00 | 78.17 | 73.36 | 83.33 | 71.83 |

---

## Best Sampling Technique per Model

| Model | Best Sampling Technique | Accuracy (%) |
|------|------------------------|--------------|
| M1 | Sampling4 (NearMiss) | 100.00 |
| M2 | Sampling2 (Random Over Sampling) | 98.91 |
| M3 | Sampling2 (Random Over Sampling) | 100.00 |
| M4 | Sampling5 (SMOTE k=3) | 97.16 |
| M5 | Sampling4 (NearMiss) | 83.33 |

---

## Conclusion
This experiment demonstrates that handling class imbalance using appropriate sampling techniques significantly improves model performance. The choice of sampling method should be based on the machine learning model and dataset characteristics. There is no universally best sampling technique.




