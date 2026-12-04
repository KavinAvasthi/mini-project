"""Train, tune, evaluate and explain five classical classifiers."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SKPipeline
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    ConfusionMatrixDisplay, brier_score_loss)
from xgboost import XGBClassifier
from config import DATA, MODELS, OUTPUTS, FEATURES, NUMERIC, CATEGORICAL, SEED, load_data
from explain import category_maps, encode, explain_rows


def make_pipeline(model, neighbors=5):
    n = len(NUMERIC)
    cat_idx = list(range(n, len(FEATURES)))
    pre = ColumnTransformer([
        ('num', SKPipeline([('impute', SimpleImputer(strategy='median')),
                            ('scale', StandardScaler())]), NUMERIC),
        ('cat', SKPipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), CATEGORICAL)
    ], sparse_threshold=0)
    post = ColumnTransformer([
        ('num', 'passthrough', list(range(n))),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_idx)
    ], sparse_threshold=0)
    return Pipeline([('pre', pre), ('smote', SMOTENC(categorical_features=cat_idx,
                    random_state=SEED, k_neighbors=neighbors)), ('onehot', post), ('model', model)])


def candidates(quick=False):
    specs = {
        'Logistic Regression': (LogisticRegression(max_iter=2000, random_state=SEED), {'C': [0.1, 1, 10]}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED), {'max_depth': [3, 5, 8], 'min_samples_leaf': [5, 20]}),
        'Random Forest': (RandomForestClassifier(random_state=SEED, n_jobs=1), {'n_estimators': [100, 200], 'max_depth': [5, 10, None], 'min_samples_leaf': [2, 10]}),
        'SVM': (SVC(probability=True, random_state=SEED), {'C': [0.1, 1, 10], 'gamma': ['scale', 0.1]}),
        'XGBoost': (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric='logloss', tree_method='hist'), {'n_estimators': [100, 200], 'max_depth': [2, 4], 'learning_rate': [0.05, 0.1]})
    }
    return {name: (model, {'model__'+k: (v[:1] if quick else v) for k,v in grid.items()})
            for name, (model, grid) in specs.items()}


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
        f2=fbeta_score(y, pred, beta=2, zero_division=0), specificity=tn/(tn+fp),
        roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
        brier=brier_score_loss(y, p), threshold=float(threshold), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def choose_threshold(y, p):
    # F2 weights recall more than precision; validation set only.
    precision, recall, thresholds = precision_recall_curve(y, p)
    f2 = np.divide(5*precision[:-1]*recall[:-1], 4*precision[:-1]+recall[:-1],
                   out=np.zeros_like(thresholds), where=(4*precision[:-1]+recall[:-1])>0)
    return float(thresholds[np.argmax(f2)])


def save_figure(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def eda(x, y, out):
    pd.DataFrame({'missing': x.isna().sum(), 'missing_pct': 100*x.isna().mean()}).to_csv(out/'missing_values.csv')
    x.describe(include='all').to_csv(out/'data_summary.csv')
    fig, ax = plt.subplots(); counts = y.value_counts().sort_index(); ax.bar(['No stroke','Stroke'], counts.values)
    ax.set_title('Training class distribution'); ax.set_ylabel('Records'); save_figure(fig,out/'class_distribution.png')
    fig, ax = plt.subplots(); ax.barh(x.columns, x.isna().sum()); ax.set_title('Training missing values'); save_figure(fig,out/'missing_values.png')
    for c in NUMERIC:
        fig, ax = plt.subplots()
        for label in (0,1): ax.hist(x.loc[y==label,c].dropna(), bins=25, density=True, alpha=.5, label=f'Stroke={label}')
        ax.set(xlabel=c, ylabel='Density', title=f'Training distribution: {c}'); ax.legend(); save_figure(fig,out/f'eda_{c}.png')


def main(args):
    out, models = Path(args.output_dir), Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)
    x, y = load_data(args.data)
    x_dev, x_test, y_dev, y_test = train_test_split(x,y,test_size=.2,stratify=y,random_state=SEED)
    x_train, x_val, y_train, y_val = train_test_split(x_dev,y_dev,test_size=.25,stratify=y_dev,random_state=SEED)
    folds = 3 if args.quick else 5
    min_minority = int(y_train.value_counts().min())
    min_fold_minority = min_minority - int(np.ceil(min_minority/folds))
    if min_fold_minority < 2: raise ValueError('Not enough minority records for cross-validated SMOTENC.')
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    eda(x_train,y_train,out)
    fitted, results, all_params = {}, [], {}
    for name,(model,grid) in candidates(args.quick).items():
        print(f'Training {name}...', flush=True); start = time.perf_counter()
        search = GridSearchCV(make_pipeline(model,min(5,min_fold_minority-1)), grid, cv=cv,
            scoring='average_precision', n_jobs=args.jobs, error_score='raise', refit=True)
        search.fit(x_train,y_train)
        fitted[name] = search.best_estimator_; all_params[name] = search.best_params_
        p = fitted[name].predict_proba(x_val)[:,1]
        results.append(dict(model=name, cv_pr_auc=search.best_score_, fit_seconds=time.perf_counter()-start,
                            **metrics(y_val,p,.5)))
        pd.DataFrame(search.cv_results_).to_csv(out/(name.lower().replace(' ','_')+'_grid.csv'),index=False)
    ranking = pd.DataFrame(results).sort_values('cv_pr_auc',ascending=False)
    ranking.to_csv(out/'model_comparison_validation.csv',index=False)
    best = str(ranking.iloc[0]['model']); print(f'Selected by training CV PR-AUC: {best}',flush=True)
    # Calibration uses only original training folds; resampling remains inside pipeline fit.
    calibrated = CalibratedClassifierCV(fitted[best], method='sigmoid', cv=cv, ensemble=False, n_jobs=args.jobs)
    calibrated.fit(x_train,y_train)
    p_val = calibrated.predict_proba(x_val)[:,1]; threshold = choose_threshold(y_val,p_val)
    # Test is used only after model selection, calibration and threshold choice.
    p_test = calibrated.predict_proba(x_test)[:,1]
    final = metrics(y_test,p_test,threshold)
    test_results = []
    fig_roc, ax_roc = plt.subplots(); fig_pr, ax_pr = plt.subplots()
    for name, model in fitted.items():
        p = model.predict_proba(x_test)[:,1]
        test_results.append(dict(model=name, variant='uncalibrated', **metrics(y_test,p,.5)))
        fpr,tpr,_ = roc_curve(y_test,p); ax_roc.plot(fpr,tpr,label=f'{name} ({roc_auc_score(y_test,p):.3f})')
        pr,re,_ = precision_recall_curve(y_test,p); ax_pr.plot(re,pr,label=f'{name} ({average_precision_score(y_test,p):.3f})')
    test_results.append(dict(model=best,variant='selected_calibrated',**final))
    pd.DataFrame(test_results).to_csv(out/'model_comparison_test.csv',index=False)
    ax_roc.plot([0,1],[0,1],'--'); ax_roc.set(xlabel='False positive rate',ylabel='True positive rate',title='Test ROC curves'); ax_roc.legend(fontsize=8)
    save_figure(fig_roc,out/'roc_curves.png')
    ax_pr.axhline(y_test.mean(),linestyle='--',label='Prevalence baseline'); ax_pr.set(xlabel='Recall',ylabel='Precision',title='Test precision-recall curves'); ax_pr.legend(fontsize=8)
    save_figure(fig_pr,out/'precision_recall_curves.png')
    fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y_test,(p_test>=threshold).astype(int),display_labels=['No stroke','Stroke'],ax=ax,colorbar=False)
    ax.set_title(f'{best}: selected threshold'); save_figure(fig,out/'confusion_matrix.png')
    observed,predicted=calibration_curve(y_test,p_test,n_bins=5,strategy='quantile'); fig,ax=plt.subplots(); ax.plot(predicted,observed,'o-'); ax.plot([0,1],[0,1],'--'); ax.set(xlabel='Mean predicted score',ylabel='Observed fraction',title='Test calibration (limited sample)'); save_figure(fig,out/'calibration.png')
    tree=fitted['Decision Tree']; pre=tree.named_steps['pre']; post=tree.named_steps['onehot']; ordinal=pre.named_transformers_['cat'].named_steps['ordinal']; ohe=post.named_transformers_['cat']
    names=[c+' (scaled)' for c in NUMERIC]
    for c, original, encoded in zip(CATEGORICAL,ordinal.categories_,ohe.categories_):
        names += [f'{c}={original[int(v)]}' if 0<=int(v)<len(original) else f'{c}=unknown' for v in encoded]
    (out/'decision_tree_rules.txt').write_text('Rules from comparison Decision Tree, not necessarily selected model. Numeric values are standardized.\n\n'+export_text(tree.named_steps['model'],feature_names=names),encoding='utf-8')
    pd.DataFrame({'actual':y_test.to_numpy(),'score':p_test,'prediction':(p_test>=threshold).astype(int)}).to_csv(out/'test_predictions.csv',index=False)
    maps=category_maps(x_train); background=encode(x_train.sample(min(40,len(x_train)),random_state=SEED),maps)
    meta=dict(model=best, threshold=threshold, threshold_method='Maximum validation F2', selection_metric='Cross-validated average precision',
              records=len(x), splits={'train':len(x_train),'validation':len(x_val),'test':len(x_test)}, test_prevalence=float(y_test.mean()),
              test_majority_accuracy=float(y_test.value_counts(normalize=True).max()), validation_metrics=metrics(y_val,p_val,threshold),test_metrics=final,
              best_params=all_params, quick=args.quick)
    joblib.dump(dict(model=calibrated,maps=maps,background=background,metadata=meta),models/'stroke_model.joblib')
    (out/'metrics.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    if not args.skip_shap:
        print('Generating SHAP explanations...',flush=True)
        sample=x_test.sample(min(args.shap_samples,len(x_test)),random_state=SEED)
        sv=explain_rows(calibrated,maps,background,sample)
        importance=pd.Series(np.abs(sv.values).mean(axis=0),index=FEATURES).sort_values(ascending=False)
        importance.rename('mean_abs_shap').to_csv(out/'shap_feature_importance.csv')
        fig,ax=plt.subplots(); importance.sort_values().plot.barh(ax=ax); ax.set(xlabel='Mean absolute SHAP value (score units)',title='Global feature importance'); save_figure(fig,out/'shap_importance.png')
        example=pd.DataFrame({'feature':FEATURES,'value':sample.iloc[0].astype(str).values,'shap':sv.values[0]}); example.to_csv(out/'shap_example.csv',index=False)
        fig,ax=plt.subplots(); example.sort_values('shap').plot.barh(x='feature',y='shap',legend=False,ax=ax); ax.set(xlabel='Contribution to model score',title='Example individual SHAP explanation'); save_figure(fig,out/'shap_example.png')
    summary=['# Generated experiment results','',f'Selected model: **{best}**',f'Records: {len(x)}; splits: {meta["splits"]}',f'Validation-selected threshold: {threshold:.4f}',f'Test majority-class baseline accuracy: {meta["test_majority_accuracy"]:.4f}','','## Held-out test metrics','']
    summary += [f'- {k}: {v:.4f}' for k,v in final.items()]
    summary += ['', 'PR-AUC here means average precision. No external validation; not a diagnostic tool.']
    (out/'RESULTS.md').write_text('\n'.join(summary),encoding='utf-8')
    print(json.dumps(final,indent=2),flush=True); print(f'Model saved to {models}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA); parser.add_argument('--output-dir',type=Path,default=OUTPUTS); parser.add_argument('--model-dir',type=Path,default=MODELS)
    parser.add_argument('--jobs',type=int,default=2); parser.add_argument('--quick',action='store_true',help='One parameter combination per algorithm; 3-fold CV')
    parser.add_argument('--skip-shap',action='store_true'); parser.add_argument('--shap-samples',type=int,default=60)
    main(parser.parse_args())
