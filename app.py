"""Educational Streamlit dashboard. Launch with python -m streamlit run app.py."""
import json
import joblib
import pandas as pd
import streamlit as st
from config import MODELS, OUTPUTS, FEATURES, normalize
from explain import explain_rows

st.set_page_config(page_title='Stroke Risk Screening | ML Project', page_icon='🧠', layout='wide')
st.title('Brain Stroke Risk Screening')
st.caption('Project 89 · Traditional machine learning · Educational research prototype')
st.warning('Not a diagnosis or clinical decision tool. If someone has sudden facial drooping, arm weakness, speech difficulty, sudden severe headache, or other suspected stroke symptoms, seek emergency medical care immediately regardless of this model’s output.')

@st.cache_resource
def load_bundle(path, modified):
    return joblib.load(path)

path=MODELS/'stroke_model.joblib'
if not path.exists():
    st.info('No trained model found. Download the Kaggle CSV into dataset/ and run `python train.py` first.')
    st.stop()
try:
    bundle=load_bundle(str(path),path.stat().st_mtime_ns)
except Exception as e:
    st.error(f'Unable to load model. Retrain using the same Python environment: {e}'); st.stop()
model=bundle['model']; meta=bundle['metadata']; threshold=meta['threshold']
page, evaluation, about=st.tabs(['Patient screening','Model evaluation','About the project'])
with page:
    st.subheader('Enter clinical and demographic information')
    with st.form('patient'):
        a,b,c=st.columns(3)
        with a:
            age=st.number_input('Age (years)',0.08,120.0,55.0,0.5)
            gender=st.selectbox('Gender',['Male','Female','Other'])
            hypertension=st.selectbox('Hypertension',['No','Yes'])
            heart=st.selectbox('Heart disease',['No','Yes'])
        with b:
            glucose=st.number_input('Average glucose (mg/dL)',1.0,600.0,110.0,1.0)
            missing_bmi=st.checkbox('BMI unavailable')
            bmi=st.number_input('BMI (kg/m²)',5.0,100.0,25.0,0.1,disabled=missing_bmi)
            married=st.selectbox('Ever married',['Yes','No'])
        with c:
            work=st.selectbox('Work type',['Private','Self-employed','Govt_job','children','Never_worked'])
            residence=st.selectbox('Residence type',['Urban','Rural'])
            smoke=st.selectbox('Smoking status',['never smoked','formerly smoked','smokes','Unknown'])
        submitted=st.form_submit_button('Generate model prediction',type='primary')
    if submitted:
        raw=pd.DataFrame([dict(age=age,gender=gender,hypertension=int(hypertension=='Yes'),heart_disease=int(heart=='Yes'),
            avg_glucose_level=glucose,bmi=None if missing_bmi else bmi,ever_married=married,work_type=work,
            Residence_type=residence,smoking_status=smoke)])
        x=normalize(raw); score=float(model.predict_proba(x)[0,1]); st.session_state['prediction']=(x,score)
    if 'prediction' in st.session_state:
        x,score=st.session_state['prediction']; a,b=st.columns(2)
        a.metric('Model score',f'{score:.1%}'); b.metric('Research threshold',f'{threshold:.1%}')
        if score>=threshold: st.warning('Above the research screening threshold.')
        else: st.info('Below the research screening threshold. This does not rule out stroke or future risk.')
        st.caption('Calibrated estimate for the dataset’s recorded stroke label, not a validated future-risk probability. No time horizon is available.')
        unknown=[c for c in bundle['maps'] if x[c].notna().iloc[0] and x[c].iloc[0] not in bundle['maps'][c]]
        if unknown: st.warning('Previously unseen categories: '+', '.join(unknown)+'. Explanations may be unreliable.')
        st.subheader('Why did the model produce this score?')
        if st.button('Calculate individual SHAP explanation',disabled=bool(unknown)):
            try:
                with st.spinner('Calculating model explanations...'):
                    sv=explain_rows(model,bundle['maps'],bundle['background'],x)
                contributions=pd.DataFrame({'Feature':FEATURES,'Entered value':x.iloc[0].astype(str).values,'SHAP contribution':sv.values[0]})
                contributions=contributions.sort_values('SHAP contribution',key=lambda col:col.abs(),ascending=False)
                st.bar_chart(contributions.set_index('Feature')['SHAP contribution'],horizontal=True)
                st.dataframe(contributions,hide_index=True,use_container_width=True)
                st.caption(f'Background score: {float(sv.base_values[0]):.3f}. Positive contributions raise the model score; negative contributions lower it. Associations are not causes.')
            except Exception as e: st.error(f'Explanation failed: {e}')
with evaluation:
    st.subheader('Held-out test results')
    st.caption(f'Selected model: {meta["model"]} · {meta["records"]} records · {"Quick" if meta["quick"] else "Full"} training mode')
    m=meta['test_metrics']; cols=st.columns(4)
    for col,(label,key) in zip(cols,[('Accuracy','accuracy'),('Recall','recall'),('F1','f1'),('PR-AUC (AP)','pr_auc')]): col.metric(label,f'{m[key]:.3f}')
    st.write(f'Majority-class accuracy baseline: {meta["test_majority_accuracy"]:.1%}. ROC-AUC: {m["roc_auc"]:.3f}.')
    csv=OUTPUTS/'model_comparison_test.csv'
    if csv.exists(): st.dataframe(pd.read_csv(csv),hide_index=True,use_container_width=True)
    for name in ['confusion_matrix.png','roc_curves.png','precision_recall_curves.png','calibration.png','shap_importance.png']:
        if (OUTPUTS/name).exists(): st.image(str(OUTPUTS/name),use_container_width=True)
with about:
    st.markdown('''**Workflow:** stratified split → imputation and scaling → SMOTENC on training folds → one-hot encoding → GridSearchCV → probability calibration → validation threshold → held-out evaluation → SHAP.

    **Algorithms:** Logistic Regression, Decision Tree, Random Forest, SVM and XGBoost.

    **Limitations:** retrospective public dataset, rare positive labels, no acute symptoms or timing, no independent clinical validation. Demographics can reflect dataset bias. SHAP describes model behavior, not medical causality.

    **Data source:** [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).''')
