"""Model-agnostic SHAP on the original clinical features (not one-hot columns)."""
import numpy as np
import pandas as pd
from config import FEATURES, NUMERIC, CATEGORICAL, SEED


def category_maps(x):
    return {c: sorted(x[c].dropna().unique().tolist()) for c in CATEGORICAL}


def encode(x, maps):
    result = x[FEATURES].copy()
    for c in CATEGORICAL:
        codes = result[c].map({v: i for i, v in enumerate(maps[c])})
        result[c] = codes.fillna(-2).where(result[c].notna(), -1)
    return result.astype(float)


def decode(values, maps):
    result = pd.DataFrame(np.asarray(values), columns=FEATURES)
    for c in CATEGORICAL:
        result[c] = result[c].map({**dict(enumerate(maps[c])), -2: '__unseen__'}).astype(object)
        result[c] = result[c].where(result[c].notna(), np.nan)
    return result


def build_explainer(model, maps, background):
    import shap
    def predict(values):
        return model.predict_proba(decode(values, maps))[:, 1]
    return shap.Explainer(predict, shap.maskers.Independent(background, max_samples=len(background)),
                          algorithm='permutation', feature_names=FEATURES, seed=SEED)


def explain_rows(model, maps, background, rows):
    explainer = build_explainer(model, maps, background)
    return explainer(encode(rows, maps), max_evals=5 * (2 * len(FEATURES) + 1), silent=True)
