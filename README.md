# Fraud Detection Pipeline

A machine learning pipeline to detect fraudulent credit card transactions using classification algorithms, built as part of DecodeLabs Data Science Industrial Training (Project 2).

## Problem Statement
Financial datasets are highly imbalanced — only 0.17% of transactions in this dataset are fraudulent. A model that predicts "legitimate" every time would achieve 99.83% accuracy while catching zero fraud. This project builds a leak-free pipeline that properly handles class imbalance and evaluates using metrics that matter: Precision, Recall, and ROC-AUC.

## Dataset
- Source: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- 284,807 transactions, 31 features (PCA-anonymized `V1`-`V28`, `Time`, `Amount`, `Class`)
- 492 fraud cases (0.17%)

## Approach
1. **Train/Test split (80/20, stratified)** — done before any resampling to avoid data leakage
2. **imblearn Pipeline** — combines `StandardScaler` (for Logistic Regression only), `SMOTE`, and the classifier into a single pipeline
3. **SMOTE** applied only inside training folds during cross-validation (never on test data)
4. **GridSearchCV** — 5-fold (3-fold for Random Forest) cross-validation, tuned on ROC-AUC
5. **Two models compared**: Logistic Regression and Random Forest

## Results (on untouched test set)

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Precision | 0.059 | **0.515** |
| Recall | 0.918 | 0.888 |
| ROC-AUC | 0.972 | **0.985** |

**Random Forest** was selected as the final model — it offers a much better precision/recall balance, drastically reducing false positives (1433 → 82) with only a small drop in recall.

## Tech Stack
- Python, Pandas, NumPy
- Scikit-Learn, Imbalanced-Learn (SMOTE)
- Matplotlib, Seaborn

## Project Structure
Fraud-Detection-pipeline/
├── Data/creditcard.csv
├── models/best_model.pkl
├── notebook/fraud_detection.ipynb
└── README.md

## Author
Azhar Mehmood — Data Science Intern, DecodeLabs
