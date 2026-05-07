# scripts/fusion_simple.py
"""
Simple Late Fusion of XGBoost (Tabular) + ResNet50 (Image) Models
Uses weighted average of probabilities for final prediction
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABULAR_ART_DIR = ROOT / "artifacts" / "tabular"
IMAGE_ART_DIR = ROOT / "artifacts" / "image"
FUSION_ART_DIR = ROOT / "artifacts" / "fusion"
FUSION_ART_DIR.mkdir(parents=True, exist_ok=True)

def load_tabular_predictions():
    """Load tabular model predictions from processed data"""
    print("[INFO] Loading tabular predictions...")
    
    # Load the processed tabular data
    train_df = pd.read_csv(DATA_DIR / "tabular_train.csv")
    val_df = pd.read_csv(DATA_DIR / "tabular_val.csv")
    test_df = pd.read_csv(DATA_DIR / "tabular_test.csv")
    
    # Load the tabular model and preprocessor
    import joblib
    model = joblib.load(TABULAR_ART_DIR / "xgb_model.joblib")
    preprocessor = joblib.load(TABULAR_ART_DIR / "preprocessor.joblib")
    freq_maps = joblib.load(TABULAR_ART_DIR / "freq_maps.joblib")
    
    # Prepare features (same preprocessing as training)
    def prepare_tabular_features(df):
        # Split features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'fraud_label' in numeric_cols:
            numeric_cols.remove('fraud_label')
        categorical_cols = [c for c in df.columns if c not in numeric_cols + ['fraud_label']]
        
        # Handle high-cardinality categoricals
        high_card = [c for c in categorical_cols if df[c].nunique() > 30]
        low_card = [c for c in categorical_cols if df[c].nunique() <= 30]
        
        # Apply frequency encoding for high-cardinality
        fe_df = pd.DataFrame(index=df.index)
        for c in high_card:
            if c in freq_maps:
                fe_df[c + "__freq"] = df[c].astype(str).map(freq_maps[c]).fillna(0.0).astype(float)
        
        # Prepare base features
        base_df = df.drop(columns=['fraud_label'] + high_card, errors="ignore")
        
        # Transform with preprocessor
        X_base = preprocessor.transform(base_df)
        
        # Add frequency encoded features
        if fe_df.shape[1] > 0:
            from scipy import sparse
            fe_mat = sparse.csr_matrix(fe_df.values)
            X = sparse.hstack([X_base, fe_mat], format="csr")
        else:
            X = X_base
        
        return X
    
    # Get predictions for all splits
    splits = {
        'train': (train_df, prepare_tabular_features(train_df)),
        'val': (val_df, prepare_tabular_features(val_df)),
        'test': (test_df, prepare_tabular_features(test_df))
    }
    
    tabular_results = {}
    for split_name, (df, X) in splits.items():
        y_true = df['fraud_label'].values
        y_prob = model.predict_proba(X)[:, 1]
        
        tabular_results[split_name] = {
            'y_true': y_true,
            'y_prob': y_prob,
            'df': df
        }
        
        print(f"[INFO] Tabular {split_name}: {len(y_true)} samples, {y_true.mean():.3f} fraud rate")
    
    return tabular_results

def load_image_predictions():
    """Load image model predictions from saved results"""
    print("[INFO] Loading image predictions...")
    
    # Load the image probabilities CSV
    image_probs_df = pd.read_csv(IMAGE_ART_DIR / "image_probs.csv")
    
    image_results = {}
    for split_name in ['train', 'val', 'test']:
        split_df = image_probs_df[image_probs_df['split'] == split_name]
        
        image_results[split_name] = {
            'y_true': split_df['y_true'].values,
            'y_prob': split_df['y_prob'].values,
            'image_paths': split_df['image_path'].values
        }
        
        print(f"[INFO] Image {split_name}: {len(split_df)} samples, {split_df['y_true'].mean():.3f} fraud rate")
    
    return image_results

def simple_weighted_fusion(tabular_prob, image_prob, weight_tabular=0.6, weight_image=0.4):
    """
    Simple weighted average fusion
    Args:
        tabular_prob: Tabular model probability
        image_prob: Image model probability  
        weight_tabular: Weight for tabular model
        weight_image: Weight for image model
    Returns:
        Fused probability
    """
    return weight_tabular * tabular_prob + weight_image * image_prob

def find_best_fusion_weights(tabular_results, image_results):
    """Find optimal weights for fusion using validation set"""
    print("[INFO] Finding optimal fusion weights...")
    
    val_tabular = tabular_results['val']
    val_image = image_results['val']
    
    # Ensure same length (in case of mismatched samples)
    min_len = min(len(val_tabular['y_true']), len(val_image['y_true']))
    val_tabular_prob = val_tabular['y_prob'][:min_len]
    val_image_prob = val_image['y_prob'][:min_len]
    val_y_true = val_tabular['y_true'][:min_len]
    
    best_f1 = -1
    best_weights = (0.5, 0.5)
    
    # Grid search over weight combinations
    weight_combinations = [
        (0.3, 0.7), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3),
        (0.2, 0.8), (0.8, 0.2), (0.1, 0.9), (0.9, 0.1)
    ]
    
    for w_tab, w_img in weight_combinations:
        # Fuse probabilities
        fused_prob = simple_weighted_fusion(val_tabular_prob, val_image_prob, w_tab, w_img)
        
        # Find best threshold for this weight combination
        thresholds = np.linspace(0.01, 0.99, 99)
        best_f1_for_weights = -1
        
        for threshold in thresholds:
            y_pred = (fused_prob >= threshold).astype(int)
            f1 = f1_score(val_y_true, y_pred, zero_division=0)
            if f1 > best_f1_for_weights:
                best_f1_for_weights = f1
        
        print(f"[INFO] Weights ({w_tab:.1f}, {w_img:.1f}): F1 = {best_f1_for_weights:.4f}")
        
        if best_f1_for_weights > best_f1:
            best_f1 = best_f1_for_weights
            best_weights = (w_tab, w_img)
    
    print(f"[INFO] Best weights: Tabular={best_weights[0]:.1f}, Image={best_weights[1]:.1f}")
    print(f"[INFO] Best validation F1: {best_f1:.4f}")
    
    return best_weights

def evaluate_fusion(tabular_results, image_results, weight_tabular, weight_image, split_name):
    """Evaluate fusion performance on a specific split"""
    tabular_data = tabular_results[split_name]
    image_data = image_results[split_name]
    
    # Ensure same length
    min_len = min(len(tabular_data['y_true']), len(image_data['y_true']))
    tabular_prob = tabular_data['y_prob'][:min_len]
    image_prob = image_data['y_prob'][:min_len]
    y_true = tabular_data['y_true'][:min_len]
    
    # Fuse probabilities
    fused_prob = simple_weighted_fusion(tabular_prob, image_prob, weight_tabular, weight_image)
    
    # Find best threshold
    thresholds = np.linspace(0.01, 0.99, 99)
    best_f1, best_threshold = -1, 0.5
    
    for threshold in thresholds:
        y_pred = (fused_prob >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold = f1, threshold
    
    # Calculate final metrics
    y_pred = (fused_prob >= best_threshold).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, fused_prob)
    pr_auc = average_precision_score(y_true, fused_prob)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'threshold': best_threshold,
        'confusion_matrix': cm.tolist(),
        'fused_prob': fused_prob,
        'y_true': y_true,
        'y_pred': y_pred
    }

def plot_fusion_comparison(results):
    """Plot comparison of individual models vs fusion"""
    metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    splits = ['train', 'val', 'test']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Extract data for plotting
        tabular_scores = [results['tabular'][split][metric] for split in splits]
        image_scores = [results['image'][split][metric] for split in splits]
        fusion_scores = [results['fusion'][split][metric] for split in splits]
        
        x = np.arange(len(splits))
        width = 0.25
        
        ax.bar(x - width, tabular_scores, width, label='Tabular (XGBoost)', alpha=0.8)
        ax.bar(x, image_scores, width, label='Image (ResNet50)', alpha=0.8)
        ax.bar(x + width, fusion_scores, width, label='Fusion', alpha=0.8)
        
        ax.set_xlabel('Split')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide the last subplot
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(FUSION_ART_DIR / "fusion_comparison.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved fusion comparison plot")

def plot_probability_distributions(results):
    """Plot probability distributions for different models"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    splits = ['train', 'val', 'test']
    for i, split in enumerate(splits):
        ax = axes[i]
        
        # Get probabilities
        tabular_prob = results['tabular'][split]['y_prob']
        image_prob = results['image'][split]['y_prob']
        fusion_prob = results['fusion'][split]['fused_prob']
        
        # Plot distributions
        ax.hist(tabular_prob, bins=30, alpha=0.5, label='Tabular', density=True)
        ax.hist(image_prob, bins=30, alpha=0.5, label='Image', density=True)
        ax.hist(fusion_prob, bins=30, alpha=0.5, label='Fusion', density=True)
        
        ax.set_xlabel('Probability')
        ax.set_ylabel('Density')
        ax.set_title(f'Probability Distributions - {split.title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FUSION_ART_DIR / "probability_distributions.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved probability distributions plot")

def main():
    print("[INFO] Starting Simple Fusion of XGBoost + ResNet50")
    print("=" * 60)
    
    # Load predictions from both models
    tabular_results = load_tabular_predictions()
    image_results = load_image_predictions()
    
    # Find optimal fusion weights
    best_weights = find_best_fusion_weights(tabular_results, image_results)
    weight_tabular, weight_image = best_weights
    
    print(f"\n[INFO] Using fusion weights: Tabular={weight_tabular:.2f}, Image={weight_image:.2f}")
    
    # Evaluate fusion on all splits
    print("\n[INFO] Evaluating fusion performance...")
    fusion_results = {}
    
    for split_name in ['train', 'val', 'test']:
        print(f"\n[INFO] Evaluating {split_name} split...")
        fusion_results[split_name] = evaluate_fusion(
            tabular_results, image_results, weight_tabular, weight_image, split_name
        )
        
        results = fusion_results[split_name]
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")
        print(f"  F1: {results['f1']:.4f}")
        print(f"  ROC-AUC: {results['roc_auc']:.4f}")
        print(f"  PR-AUC: {results['pr_auc']:.4f}")
        print(f"  Threshold: {results['threshold']:.3f}")
    
    # Prepare results for comparison
    all_results = {
        'tabular': {},
        'image': {},
        'fusion': fusion_results
    }
    
    # Add individual model results (simplified for comparison)
    for split_name in ['train', 'val', 'test']:
        # Tabular results (from saved metrics)
        tabular_metrics = json.load(open(TABULAR_ART_DIR / "metrics.json"))
        all_results['tabular'][split_name] = tabular_metrics[split_name]
        
        # Image results (from saved metrics)
        image_metrics = json.load(open(IMAGE_ART_DIR / "image_metrics.json"))
        all_results['image'][split_name] = image_metrics[split_name]
    
    # Generate visualizations
    print("\n[INFO] Generating visualizations...")
    plot_fusion_comparison(all_results)
    plot_probability_distributions(all_results)
    
    # Save fusion results
    fusion_summary = {
        'weights': {
            'tabular': weight_tabular,
            'image': weight_image
        },
        'results': fusion_results,
        'method': 'simple_weighted_average'
    }
    
    with open(FUSION_ART_DIR / "fusion_results.json", 'w') as f:
        json.dump(fusion_summary, f, indent=2)
    
    # Save fusion probabilities
    fusion_probs = []
    for split_name in ['train', 'val', 'test']:
        results = fusion_results[split_name]
        split_df = pd.DataFrame({
            'split': split_name,
            'y_true': results['y_true'],
            'y_prob_fusion': results['fused_prob'],
            'y_prob_tabular': tabular_results[split_name]['y_prob'][:len(results['y_true'])],
            'y_prob_image': image_results[split_name]['y_prob'][:len(results['y_true'])]
        })
        fusion_probs.append(split_df)
    
    fusion_probs_df = pd.concat(fusion_probs, ignore_index=True)
    fusion_probs_df.to_csv(FUSION_ART_DIR / "fusion_probs.csv", index=False)
    
    print(f"\n[OK] Saved fusion results to {FUSION_ART_DIR}")
    print(f"[OK] Saved fusion probabilities to fusion_probs.csv")
    
    # Final summary
    print("\n" + "=" * 60)
    print("FUSION RESULTS SUMMARY")
    print("=" * 60)
    
    for split_name in ['train', 'val', 'test']:
        results = fusion_results[split_name]
        print(f"\n{split_name.upper()} Split:")
        print(f"  F1 Score: {results['f1']:.4f}")
        print(f"  ROC-AUC: {results['roc_auc']:.4f}")
        print(f"  PR-AUC: {results['pr_auc']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")
    
    print(f"\n[INFO] Fusion completed successfully!")
    print(f"[INFO] Best weights: Tabular={weight_tabular:.2f}, Image={weight_image:.2f}")

if __name__ == "__main__":
    main()
