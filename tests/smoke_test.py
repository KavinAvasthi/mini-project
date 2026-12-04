"""Synthetic software check only; never use these data or scores in the report."""
import sys
from pathlib import Path
import tempfile
import subprocess
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    rng=np.random.default_rng(42); n=240
    df=pd.DataFrame({'id':np.arange(n),'age':rng.uniform(18,85,n), 'gender':rng.choice(['Male','Female'],n),
        'hypertension':rng.integers(0,2,n),'heart_disease':rng.integers(0,2,n),'ever_married':rng.choice(['Yes','No'],n),
        'work_type':rng.choice(['Private','Govt_job','Self-employed'],n),'Residence_type':rng.choice(['Urban','Rural'],n),
        'avg_glucose_level':rng.uniform(60,200,n),'bmi':rng.uniform(18,40,n),'smoking_status':rng.choice(['never smoked','smokes','formerly smoked','Unknown'],n)})
    df.loc[rng.choice(n,15,replace=False),'bmi']=np.nan
    df['stroke']=0; df.loc[rng.choice(n,48,replace=False),'stroke']=1
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); df.to_csv(p/'fixture.csv',index=False)
        subprocess.run([sys.executable,str(ROOT/'train.py'),'--data',str(p/'fixture.csv'),'--output-dir',str(p/'outputs'),'--model-dir',str(p/'models'),'--quick','--jobs','1','--shap-samples','2'],check=True)
        for f in ['metrics.json','confusion_matrix.png','shap_importance.png','decision_tree_rules.txt']:
            assert (p/'outputs'/f).exists(), f
        assert (p/'models'/'stroke_model.joblib').exists()
    print('PASS: synthetic workflow only. No clinical performance inferred.')

if __name__=='__main__': main()
