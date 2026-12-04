# Project 89 — Brain Stroke Detection Using Traditional Machine Learning and Enhanced Algorithms

**Domain:** Healthcare, predictive analytics, biomedical data science  
**Student:** [Kavin Avasthi,Kartik Saxena,Anuradha]  
**Programme:** B.Tech  
**Institution:** [GLA University]  
**Status:** Implementation prepared; real-dataset experiment pending.

## Abstract
Stroke is a medical emergency requiring prompt assessment. This project implements a retrospective stroke-label screening prototype using structured clinical and demographic data. Logistic Regression, Decision Tree, Random Forest, Support Vector Machine and XGBoost are compared through stratified cross-validation. Missing values and categorical features are handled within a preprocessing pipeline, with SMOTENC for class imbalance. Average precision drives model selection; probability calibration and a validation-selected F2 threshold support evaluation. SHAP provides global and individual model explanations. A Streamlit interface presents model scores and explanations for educational use. The dataset lacks acute symptoms and temporal outcomes; the prototype is not a clinical diagnostic or future-risk tool.

## 1. Introduction and objectives
The aim is to investigate whether traditional supervised algorithms identify associations between recorded stroke status and patient characteristics. Objectives: prepare clinical data, compare five classifiers, handle rare outcomes without test leakage, evaluate discriminatory and calibration performance, explain predictions, and create a usable interface.

## 2. Dataset
The public Kaggle Stroke Prediction Dataset (fedesoriano) is commonly distributed with 5,110 records. It includes age, gender, hypertension, heart disease, ever married, work type, residence type, average glucose level, BMI, smoking status, and binary stroke status. The patient ID is excluded. Missing BMI values are imputed within training folds. The observed label is not accompanied by a future prediction horizon or acute symptom data.

## 3. System design
CSV → schema checks → stratified train/validation/test split → fold-specific preprocessing → SMOTENC → one-hot encoding → GridSearchCV → selected model calibration → validation threshold selection → held-out test evaluation → SHAP → Streamlit.

The 60/20/20 split uses a fixed seed. Numeric columns are median-imputed and standardized. Categorical columns are mode-imputed and ordinal encoded for SMOTENC, which generates minority samples while respecting categorical values. One-hot encoding prevents artificial category ordering in the classifiers. Fitting and oversampling take place only within training folds.

## 4. Algorithms
Logistic Regression estimates a linear log-odds relationship. Decision Trees learn hierarchical feature splits. Random Forest averages predictions from multiple trees. SVM uses a kernel to learn nonlinear separation. XGBoost builds boosted trees that iteratively reduce a loss. GridSearchCV compares hyperparameters with average precision on training folds; sigmoid calibration uses out-of-fold scores on original-distribution data. The selected threshold maximizes validation F2, giving greater emphasis to recall.

## 5. Evaluation
Accuracy measures the proportion of correct classifications; precision measures the proportion of predicted positives that are true positives; recall measures the fraction of true positives detected. F1 balances precision and recall, whereas F2 emphasizes recall. ROC-AUC measures ranking across sensitivity and false-positive rate; average precision summarizes the precision-recall curve for rare events. Specificity, confusion matrix and Brier score supplement the analysis. The majority-class baseline must be reported, since accuracy alone can obscure missed stroke labels.

## 6. Results (complete after training)
Run `python train.py` with the original dataset. Copy the actual values from `outputs/metrics.json` and `outputs/model_comparison_test.csv`. Do not substitute synthetic software-test scores or the project target for measured performance.

| Metric | Observed test result |
|---|---|
| Selected model | Pending |
| Majority-class accuracy baseline | Pending |
| Accuracy | Pending |
| Precision | Pending |
| Recall | Pending |
| F1 | Pending |
| ROC-AUC | Pending |
| Average precision | Pending |
| Specificity / Brier score | Pending |

Insert the generated ROC, precision-recall, confusion matrix and calibration plots. Discuss false negatives and false positives, relative performance and whether the stated 85% accuracy target is met. A higher accuracy value is not sufficient evidence of clinical usefulness.

## 7. Explainability and deployment
Model-agnostic permutation SHAP estimates contributions in model-score units relative to a sample of training data. Global importance is mean absolute SHAP across a sample of test rows. Individual explanations show each feature's contribution. The comparison Decision Tree yields readable rules with standardized numeric features. A Streamlit application loads the model bundle and lets a user enter patient characteristics, obtain an educational score and inspect SHAP contributions and evaluation charts. Associations are not causal risk factors.

## 8. Limitations and future work
The data are retrospective and imbalanced, may contain sampling and demographic biases, and do not describe symptom timing or follow-up. Calibration and performance are internal estimates, not externally validated clinical results. Future work should include external and prospective validation, subgroup fairness checks, uncertainty intervals, missingness analysis, and clinical expert review. Avoid use for diagnosis, treatment, or reassurance in suspected stroke emergencies.

## 9. Conclusion
The project implements a reproducible comparison of traditional ML models with an explainable dashboard. Its effectiveness must be determined from the original dataset experiment and, for any clinical application, independent validation. No measured accuracy or risk-factor ranking is asserted before the experiment.

## References
- Kaggle: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
- scikit-learn documentation: https://scikit-learn.org/stable/
- imbalanced-learn: https://imbalanced-learn.org/stable/
- XGBoost: https://xgboost.readthedocs.io/
- SHAP: https://shap.readthedocs.io/
- Streamlit: https://docs.streamlit.io/
