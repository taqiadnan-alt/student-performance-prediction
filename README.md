# Predictive Modeling Using Machine Learning: Student Exam Performance

A supervised learning project predicting student exam performance from demographic and preparatory features — comparing Linear Regression, Decision Tree, and Random Forest models across both regression and classification framings.

## Overview

This project uses the [Students Performance in Exams dataset](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) (1,000 students) to predict academic outcomes from features like gender, race/ethnicity, parental education level, lunch type, and test preparation course completion.

The notebook covers two complementary modeling angles:

- **Regression** — predicting a student's exact average exam score using Linear Regression and Random Forest Regressor
- **Classification** — predicting pass/fail using Decision Tree and Random Forest Classifier, evaluated with confusion matrices and ROC curves

## What's Covered

- Missing value and duplicate checks (dataset was clean, but the check was performed and documented rather than assumed)
- Outlier detection using the IQR method, with reasoning for why outliers were kept rather than removed
- Feature engineering: `average_score` and binary `pass_fail` targets
- Categorical feature encoding
- Model comparison: Linear Regression vs. Random Forest (regression), Decision Tree vs. Random Forest (classification)
- Evaluation: RMSE, MAE, R² for regression; confusion matrices, ROC curves, AUC, and classification reports for classification
- Feature importance analysis

## Key Findings

- Test preparation course completion and parental education level are among the most informative features for predicting pass/fail outcomes
- Linear Regression and Random Forest perform similarly on the regression task, suggesting a largely linear relationship between the available demographic features and average score
- Random Forest generally edges out a single Decision Tree on classification by reducing overfitting to any one split
- Model accuracy is inherently bounded by the available features — there's no prior academic history, study hours, or attendance data, so a more predictive model would need richer inputs

## Tech Stack

- Python
- Pandas, NumPy (data handling)
- scikit-learn (modeling and evaluation)
- Matplotlib & Seaborn (visualization)
- Jupyter Notebook

## Files

- `student_performance_modeling.ipynb` — full notebook with cleaning, feature engineering, modeling, and evaluation
- `StudentsPerformance.csv` — dataset used for this analysis

## Dataset Source

[Students Performance in Exams — Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
