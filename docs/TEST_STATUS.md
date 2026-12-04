# Verification status
- Python source files compiled successfully.
- A quick end-to-end synthetic smoke test trained all five models, selected and calibrated one, chose a threshold, generated held-out metrics/plots and SHAP explanations, extracted decision rules, and saved the model. The synthetic fixture was temporary and is not a clinical dataset.
- Original Kaggle CSV unavailable in the execution environment. No real dataset performance or pre-trained model is supplied.
- Streamlit is not installed in the execution environment. Dashboard source compiles, but browser runtime was not exercised. Install requirements and train locally to launch it.
- Full hyperparameter search and real-data evaluation are pending.
