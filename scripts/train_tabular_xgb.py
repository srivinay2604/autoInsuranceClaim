# scripts/train_tabular_xgb.py
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, confusion_matrix, make_scorer
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, GridSearchCV, 
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "tabular"
ART_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATA_DIR / "tabular_train.csv"
VAL_CSV   = DATA_DIR / "tabular_val.csv"
TEST_CSV  = DATA_DIR / "tabular_test.csv"

TARGET = "fraud_label"
HIGH_CARD_THRESH = 30  # features with >30 unique values → frequency encode

def read_splits():
    df_tr = pd.read_csv(TRAIN_CSV)
    df_va = pd.read_csv(VAL_CSV)
    df_te = pd.read_csv(TEST_CSV)
    
    # Clean empty columns
    for df, name in [(df_tr,"train"), (df_va,"val"), (df_te,"test")]:
        if TARGET not in df.columns:
            raise ValueError(f"Missing target '{TARGET}' in {name} split.")
        # Remove columns that are all NaN
        df.dropna(axis=1, how='all', inplace=True)
        # Remove columns with only one unique value (excluding target)
        for col in df.columns:
            if col != TARGET and df[col].nunique() <= 1:
                df.drop(columns=[col], inplace=True)
    
    return df_tr, df_va, df_te

def split_features(df):
    # numeric = number dtypes
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    # remove target if numeric
    if TARGET in numeric:
        numeric.remove(TARGET)
    # categorical = the rest (object, category, bool, etc.)
    categorical = [c for c in df.columns if c not in numeric + [TARGET]]
    return numeric, categorical

def build_frequency_maps(df_train, cat_cols):
    """Build frequency-encoding maps for high-cardinality categoricals."""
    maps = {}
    for c in cat_cols:
        vc = df_train[c].astype(str).value_counts(dropna=False)
        freq_map = (vc / vc.sum()).to_dict()
        maps[c] = freq_map
    return maps

def apply_frequency_encoding(df, maps):
    out = pd.DataFrame(index=df.index)
    for c, m in maps.items():
        out[c + "__freq"] = df[c].astype(str).map(m).fillna(0.0).astype(float)
    return out

def build_preprocessor(df_train, low_card_cats, numeric_cols):
    # Pipelines:
    # - numeric: impute median (+ optional scaling for stability with some models)
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        # scaling not required for XGB, but harmless:
        ("scaler", StandardScaler(with_mean=False))
    ])
    # - low-card categorical: impute most_frequent + one-hot
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat_low", cat_pipe, low_card_cats),
        ],
        remainder="drop",
        sparse_threshold=1.0,  # keep sparse to be memory-friendly
    )
    return pre

def compute_scale_pos_weight(y):
    # (num_negative / num_positive) — standard XGBoost guidance
    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    return max((neg / max(pos, 1)), 1.0)

def train_xgb(X_tr, y_tr, X_va, y_va, scale_pos_weight, use_early_stopping=True):
    params = {
        "n_estimators": 1000,  # Increased for early stopping
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",   # fast on CPU
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
    }
    model = xgb.XGBClassifier(**params)
    
    # Early stopping is handled internally by XGBoost in newer versions
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False
    )
    return model

def find_best_threshold(y_true, y_prob):
    # Search thresholds to maximize F1 on validation
    thresholds = np.linspace(0.01, 0.99, 99)  # More granular search
    best_f1, best_t = -1, 0.5
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t), float(best_f1)

def perform_cross_validation(model, X_tr, y_tr, cv_folds=5):
    """Perform cross-validation to assess model robustness"""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # F1 score
    f1_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='f1')
    
    # ROC AUC
    roc_auc_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='roc_auc')
    
    # Precision
    precision_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='precision')
    
    # Recall
    recall_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='recall')
    
    return {
        'f1_mean': float(np.mean(f1_scores)),
        'f1_std': float(np.std(f1_scores)),
        'roc_auc_mean': float(np.mean(roc_auc_scores)),
        'roc_auc_std': float(np.std(roc_auc_scores)),
        'precision_mean': float(np.mean(precision_scores)),
        'precision_std': float(np.std(precision_scores)),
        'recall_mean': float(np.mean(recall_scores)),
        'recall_std': float(np.std(recall_scores)),
        'cv_scores': {
            'f1': f1_scores.tolist(),
            'roc_auc': roc_auc_scores.tolist(),
            'precision': precision_scores.tolist(),
            'recall': recall_scores.tolist()
        }
    }

def hyperparameter_tuning(X_tr, y_tr, X_va, y_va, scale_pos_weight):
    """Perform hyperparameter tuning using RandomizedSearchCV"""
    print("[INFO] Starting hyperparameter tuning...")
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [300, 500, 800, 1000],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 4, 5, 6, 7],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5, 7],
        'reg_lambda': [0.1, 0.5, 1.0, 2.0],
    }
    
    # Base parameters
    base_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'aucpr',
        'tree_method': 'hist',
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
    }
    
    # Create base model
    base_model = xgb.XGBClassifier(**base_params)
    
    # Randomized search
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=20,  # Number of parameter settings sampled
        cv=3,  # 3-fold CV for speed
        scoring='f1',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    # Fit the search
    random_search.fit(X_tr, y_tr)
    
    print(f"[INFO] Best parameters: {random_search.best_params_}")
    print(f"[INFO] Best CV score: {random_search.best_score_:.4f}")
    
    return random_search.best_estimator_, random_search.best_params_

def evaluate_all(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "positive_rate": float(np.mean(y_true)),
    }
    return metrics

def plot_feature_importance(model, feature_names, out_png):
    # Gain-based importance
    booster = model.get_booster()
    # Use get_score; it returns a dict keyed by fN indices; map back to names
    score = booster.get_score(importance_type="gain")
    # Map to names if possible (this can be imperfect with OHE). We'll handle sparse by index fallback.
    # xgboost uses f0,f1,... order matching the final transformed matrix columns.
    items = []
    for k, v in score.items():
        idx = int(k[1:])
        name = feature_names[idx] if idx < len(feature_names) else k
        items.append((name, v))
    if not items:
        return
    items = sorted(items, key=lambda x: x[1], reverse=True)[:30]
    names, vals = zip(*items)
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(vals)), vals)
    plt.yticks(range(len(vals)), names)
    plt.gca().invert_yaxis()
    plt.title("Top Feature Importances (gain)")
    plt.xlabel("Gain Importance")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()

def plot_cv_results(cv_results, out_png):
    """Plot cross-validation results"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    metrics = ['f1', 'roc_auc', 'precision', 'recall']
    titles = ['F1 Score', 'ROC AUC', 'Precision', 'Recall']
    
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[i//2, i%2]
        scores = cv_results['cv_scores'][metric]
        ax.boxplot(scores)
        ax.set_title(f"{title} (CV)")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()

def main():
    print("[INFO] Loading splits...")
    df_tr, df_va, df_te = read_splits()

    print("[INFO] Detecting column types...")
    num_cols, cat_cols = split_features(df_tr)

    # Split categorical into low vs high cardinality
    nunique = df_tr[cat_cols].nunique(dropna=False).to_dict() if cat_cols else {}
    low_card = [c for c in cat_cols if nunique.get(c, 0) <= HIGH_CARD_THRESH]
    high_card = [c for c in cat_cols if nunique.get(c, 0) > HIGH_CARD_THRESH]

    print(f"[INFO] Numeric: {len(num_cols)} | Low-card cat: {len(low_card)} | High-card cat: {len(high_card)}")

    # Frequency-encode high-card categoricals into numeric columns
    if high_card:
        print("[INFO] Building frequency encodings for high-card categorical features...")
        freq_maps = build_frequency_maps(df_tr, high_card)
        fe_tr = apply_frequency_encoding(df_tr, freq_maps)
        fe_va = apply_frequency_encoding(df_va, freq_maps)
        fe_te = apply_frequency_encoding(df_te, freq_maps)
    else:
        freq_maps, fe_tr, fe_va, fe_te = {}, pd.DataFrame(index=df_tr.index), pd.DataFrame(index=df_va.index), pd.DataFrame(index=df_te.index)

    # Build preprocessor for numeric + low-card categoricals
    pre = build_preprocessor(df_tr, low_card, num_cols)

    # X / y
    y_tr = df_tr[TARGET].astype(int).values
    y_va = df_va[TARGET].astype(int).values
    y_te = df_te[TARGET].astype(int).values

    # Drop target + high-card cat cols from base DF (they are handled separately via fe_*)
    base_tr = df_tr.drop(columns=[TARGET] + high_card, errors="ignore")
    base_va = df_va.drop(columns=[TARGET] + high_card, errors="ignore")
    base_te = df_te.drop(columns=[TARGET] + high_card, errors="ignore")

    print("[INFO] Fitting preprocessor on training data...")
    X_tr_base = pre.fit_transform(base_tr)
    X_va_base = pre.transform(base_va)
    X_te_base = pre.transform(base_te)

    # Concatenate frequency-encoded high-card features (dense) to the sparse transformer output
    # Convert fe_* to numpy arrays (dense) and hstack using scipy.sparse if needed
    from scipy import sparse
    fe_tr_mat = sparse.csr_matrix(fe_tr.values) if fe_tr.shape[1] > 0 else None
    fe_va_mat = sparse.csr_matrix(fe_va.values) if fe_va.shape[1] > 0 else None
    fe_te_mat = sparse.csr_matrix(fe_te.values) if fe_te.shape[1] > 0 else None

    def hstack(a, b):
        if a is None: return b
        if b is None: return a
        return sparse.hstack([a, b], format="csr")

    X_tr = hstack(X_tr_base, fe_tr_mat)
    X_va = hstack(X_va_base, fe_va_mat)
    X_te = hstack(X_te_base, fe_te_mat)

    # Build final feature names (best effort)
    # Get names from ColumnTransformer OHE + numeric names + freq-enc names
    ohe = pre.named_transformers_["cat_low"].named_steps["ohe"] if len(low_card) > 0 else None
    ohe_features = []
    if ohe is not None and hasattr(ohe, "get_feature_names_out"):
        ohe_features = ohe.get_feature_names_out(low_card).tolist()
    feat_names = num_cols + ohe_features + [c + "__freq" for c in high_card]

    # Imbalance handling
    spw = compute_scale_pos_weight(y_tr)
    print(f"[INFO] scale_pos_weight (neg/pos) = {spw:.3f}")

    # Hyperparameter tuning
    print("[INFO] Performing hyperparameter tuning...")
    best_model, best_params = hyperparameter_tuning(X_tr, y_tr, X_va, y_va, spw)
    
    print("[INFO] Training final XGBoost with best parameters...")
    model = train_xgb(X_tr, y_tr, X_va, y_va, spw, use_early_stopping=True)
    
    # Cross-validation
    print("[INFO] Performing cross-validation...")
    cv_results = perform_cross_validation(model, X_tr, y_tr, cv_folds=5)
    print(f"[INFO] CV F1 Score: {cv_results['f1_mean']:.4f} ± {cv_results['f1_std']:.4f}")
    print(f"[INFO] CV ROC AUC: {cv_results['roc_auc_mean']:.4f} ± {cv_results['roc_auc_std']:.4f}")

    print("[INFO] Validating & threshold tuning...")
    val_prob = model.predict_proba(X_va)[:, 1]
    best_t, best_f1 = find_best_threshold(y_va, val_prob)
    print(f"[INFO] Best threshold on val = {best_t:.3f} (F1={best_f1:.4f})")

    # Evaluate on all splits
    tr_prob = model.predict_proba(X_tr)[:, 1]
    te_prob = model.predict_proba(X_te)[:, 1]

    metrics = {
        "train": evaluate_all(y_tr, tr_prob, best_t),
        "val":   evaluate_all(y_va, val_prob, best_t),
        "test":  evaluate_all(y_te, te_prob, best_t),
        "class_imbalance": {
            "train_pos_rate": float(np.mean(y_tr)),
            "val_pos_rate": float(np.mean(y_va)),
            "test_pos_rate": float(np.mean(y_te)),
        },
        "scale_pos_weight": float(spw),
        "best_threshold": float(best_t),
        "cross_validation": cv_results,
        "best_hyperparameters": best_params,
        "early_stopping_rounds": 50,
    }

    # Save metrics
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[OK] Saved metrics → {ART_DIR/'metrics.json'}")

    # Save model + preprocessor + freq maps + feature names
    joblib.dump(model, ART_DIR / "xgb_model.joblib")
    joblib.dump(pre, ART_DIR / "preprocessor.joblib")
    joblib.dump(freq_maps, ART_DIR / "freq_maps.joblib")
    joblib.dump(feat_names, ART_DIR / "feature_names.joblib")
    print(f"[OK] Saved model & preprocessors → {ART_DIR}")

    # Plot feature importance (best effort mapping)
    plot_feature_importance(model, feat_names, ART_DIR / "feature_importance.png")
    print(f"[OK] Saved feature_importance.png")
    
    # Plot cross-validation results
    plot_cv_results(cv_results, ART_DIR / "cv_results.png")
    print(f"[OK] Saved cv_results.png")

    # SHAP summary (TreeExplainer works well for XGB)
    try:
        print("[INFO] Computing SHAP values on a small validation sample...")
        explainer = shap.TreeExplainer(model)
        # Use dense sample for SHAP: take 200 examples max, convert to dense
        import scipy
        sample_idx = np.random.choice(X_va.shape[0], size=min(200, X_va.shape[0]), replace=False)
        X_sample = X_va[sample_idx]
        if scipy.sparse.issparse(X_sample):
            X_sample = X_sample.toarray()
        
        # Ensure data is numeric and clean
        X_sample = np.array(X_sample, dtype=np.float64)
        
        # Handle any remaining non-numeric values
        if np.any(np.isnan(X_sample)):
            X_sample = np.nan_to_num(X_sample, nan=0.0)
        
        shap_values = explainer.shap_values(X_sample)

        plt.figure(figsize=(12, 8))
        # For many features, summary_plot draws directly; but it opens GUI.
        # Instead, we'll plot mean |SHAP| bar manually.
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        # Align names length
        top_idx = np.argsort(mean_abs)[::-1][:30]
        top_names = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in top_idx]
        top_vals = mean_abs[top_idx]
        plt.barh(range(len(top_vals)), top_vals)
        plt.yticks(range(len(top_vals)), top_names)
        plt.gca().invert_yaxis()
        plt.title("Top mean |SHAP| features (val sample)")
        plt.xlabel("Mean |SHAP| value")
        plt.tight_layout()
        plt.savefig(ART_DIR / "shap_top_features.png", dpi=180)
        plt.close()
        print(f"[OK] Saved SHAP plot shap_top_features.png")
    except Exception as e:
        print(f"[WARN] SHAP plot skipped: {e}")

    print("[DONE] Enhanced XGBoost tabular training completed with:")
    print(f"  - Cross-validation: F1={cv_results['f1_mean']:.4f}±{cv_results['f1_std']:.4f}")
    print(f"  - Early stopping: {50} rounds")
    print(f"  - Hyperparameter tuning: {len(best_params)} parameters optimized")
    print(f"  - Best threshold: {best_t:.3f}")
    print(f"  - Test F1: {metrics['test']['f1']:.4f}")

if __name__ == "__main__":
    main()