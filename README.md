# Project 89 — Brain Stroke Detection Using Traditional Machine Learning and Enhanced Algorithms

An end-to-end educational stroke-label classification project with five models, leakage-safe preprocessing, SMOTENC, GridSearchCV, calibration, validation-based threshold selection, held-out metrics, SHAP and Streamlit. The source dataset is retrospective and has no acute stroke symptoms or prediction horizon. This software is not a clinical diagnosis tool.

## 1. Windows / VS Code setup
Install 64-bit Python 3.11 or 3.12 from https://www.python.org/downloads/ and select **Add Python to PATH** during setup. Extract this ZIP, open the `Brain_Stroke_Detection` folder in VS Code, and open Terminal > New Terminal. Run these PowerShell commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you installed 3.12 instead, use `py -3.12`. If `py` is unavailable but `python --version` works, use `python -m venv .venv`. These commands do not require activating the environment or changing PowerShell execution policies. In VS Code, choose Python: Select Interpreter and select `.venv`.

## 2. Dataset
Download the CSV from https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset and save it as `dataset/healthcare-dataset-stroke-data.csv`. The original data is not included. Keep the column names unchanged (especially `Residence_type`). The `id` column is excluded from training.

## 3. Train the models
Quick functional run (one parameter set per model, 3-fold CV):

```powershell
.\.venv\Scripts\python.exe train.py --quick
```

Full experiment (5-fold CV and larger grids):

```powershell
.\.venv\Scripts\python.exe train.py
```

Use `--jobs 1` if your computer runs out of memory. `--skip-shap` skips offline explanations; the dashboard can still calculate individual SHAP values. `--shap-samples 30` reduces the explanation sample. Quick and full runs overwrite the same generated files by default; run full after quick for final results. Use custom `--output-dir` and `--model-dir` to keep separate experiments (the app reads default folders).

## 4. Launch the dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open the Local URL printed in the terminal (normally http://localhost:8501). Enter patient details, generate a model score and optionally calculate a SHAP explanation. Press Ctrl+C to stop the server. Only load a model file you generated yourself; joblib is unsafe for untrusted files.

## 5. Notebook and results
Open `notebooks/analysis.ipynb` in VS Code using the `.venv` kernel, or launch `python -m jupyter notebook` from the environment. The notebook explores the training split, launches the same training script and displays actual generated results. Training can take substantial time depending on hardware, particularly SVM and SHAP.

Generated in `outputs/`: missing values, descriptive statistics, EDA plots, cross-validation grid results, validation and test comparison tables, ROC and precision-recall curves, confusion matrix, calibration plot, tree decision rules, test predictions, global and individual SHAP plots, metrics.json and RESULTS.md. The model bundle is generated in `models/stroke_model.joblib`.

## Methodology and decisions
- 60% training / 20% validation / 20% held-out test, stratified by target; random seed 42.
- Numeric median imputation and standardization; categorical mode imputation and ordinal encoding, then SMOTENC and one-hot encoding. SMOTENC preserves valid categorical values, unlike plain SMOTE applied to one-hot vectors. All fitting and oversampling happen within training folds only.
- GridSearchCV ranks models by average precision (reported as PR-AUC/AP); selected model is calibrated using out-of-fold predictions on the original training distribution. Threshold maximizes validation F2, which emphasizes recall.
- All candidates are reported on the held-out test at 0.5 (uncalibrated); the selected calibrated model is also evaluated at the validation threshold. Do not choose another model based on test results.
- Global SHAP is estimated on a sample of test records using a training background and original feature names. Decision rules are from the comparison Decision Tree, even if it is not the selected classifier.
- Accuracy alone is misleading for rare stroke labels. Report recall, precision, F1, average precision, ROC-AUC, confusion matrix, specificity and Brier score. An 85% accuracy goal is not guaranteed and may be below the majority baseline.

## Project documents
`docs/PROJECT_REPORT.md` is a report draft with methodology and results instructions. `docs/PRESENTATION.pptx` is a project presentation with results clearly marked pending training. Insert the real metrics and charts after training. No clinical performance values are invented.

## Safety and limitations
The score estimates a recorded binary label in a public dataset, not the probability of stroke within a specified future period. No prospective or external clinical validation, causal claims, clinical thresholds, or acute stroke diagnosis are provided. Do not enter identifiable patient information. In a suspected stroke emergency, seek emergency care immediately rather than relying on the app.
