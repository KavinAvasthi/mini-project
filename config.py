"""Shared feature schema and paths."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset' / 'healthcare-dataset-stroke-data.csv'
MODELS = ROOT / 'models'
OUTPUTS = ROOT / 'outputs'
NUMERIC = ['age', 'avg_glucose_level', 'bmi']
CATEGORICAL = ['gender', 'hypertension', 'heart_disease', 'ever_married',
               'work_type', 'Residence_type', 'smoking_status']
FEATURES = NUMERIC + CATEGORICAL
TARGET = 'stroke'
SEED = 42


def normalize(frame):
    """Keep the original dataset names; use NaN for missing values."""
    x = frame[FEATURES].copy()
    for c in NUMERIC:
        x[c] = pd.to_numeric(x[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for c in CATEGORICAL:
        if c in ('hypertension', 'heart_disease'):
            x[c] = pd.to_numeric(x[c], errors='coerce').map({0: '0', 1: '1'})
        else:
            x[c] = x[c].astype('string').str.strip().replace('', pd.NA)
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    return x


def load_data(path=DATA):
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if 'id' in df and df['id'].duplicated().any():
        raise ValueError('Duplicate patient IDs detected. Review before splitting.')
    y = pd.to_numeric(df[TARGET], errors='coerce')
    if y.isna().any() or not set(y.unique()) == {0, 1}:
        raise ValueError('Target must contain both 0 and 1, with no missing values.')
    x = normalize(df)
    if x.isna().all().any():
        raise ValueError('At least one feature is entirely missing.')
    return x, y.astype(int)
