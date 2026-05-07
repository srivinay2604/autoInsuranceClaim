# scripts/fusion_ensemble.py
"""
Ensemble Voting Fusion of XGBoost (Tabular) + ResNet50 (Image) Models
Uses majority voting and soft voting approaches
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

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TABULAR_ART_DIR = ROOT / "artifacts" / "tabular"
IMAGE_ART_DIR = ROOT / "artifacts" / "image"
FUSION_ART_DIR = ROOT / "artifacts" / "fusion"
FUSION_ART_DIR.mkdir(parents=True, exist_ok=True)

def load_model_predictions():
    """Load predictions from both models"""
    print("[INFO] Loading model predictions...")
    
    # Load tabular predictions
    try:
        tabular_metrics = json.load(open(TABULAR_ART_DIR / "metrics.json"))
        print("[INFO] Loaded tabular metrics")
    except FileNotFoundError:
        print("[ERROR] Tabular metrics not found. Please run train_tabular_xgb.py first.")
        raise
    
    # Load image predictions
    try:
        image_probs_df = pd.read_csv(IMAGE_ART_DIR / "image_probs.csv")
        print("[INFO] Loaded image predictions")
    except FileNotFoundError:
        print("[ERROR] Image predictions not found. Please run train_image_resnet.py first.")
        raise
    
    # Load tabular data for ground truth
    try:
        train_df = pd.read_csv(DATA_DIR / "tabular_train.csv")
        val_df = pd.read_csv(DATA_DIR / "tabular_val.csv")
        test_df = pd.read_csv(DATA_DIR / "tabular_test.csv")
        print("[INFO] Loaded tabular ground truth data")
    except FileNotFoundError:
        print("[ERROR] Tabular data not found. Please run prepare_tabular.py first.")
        raise
    
    results = {}
    for split_name in ['train', 'val', 'test']:
        # Get image predictions
        image_split = image_probs_df[image_probs_df['split'] == split_name]
        
        # Get tabular ground truth
        if split_name == 'train':
            tabular_df = train_df
        elif split_name == 'val':
            tabular_df = val_df
        else:
            tabular_df = test_df
        
        # Ensure same length
        min_len = min(len(image_split), len(tabular_df))
        
        # WARNING: Using placeholder values for tabular predictions
        # In a real implementation, you would load actual tabular model predictions
        print(f"[WARN] Using placeholder tabular predictions for {split_name} split")
        
        results[split_name] = {
            'y_true': tabular_df['fraud_label'].values[:min_len],
            'tabular_prob': np.array([tabular_metrics[split_name].get('roc_auc', 0.5)] * min_len),  # Placeholder
            'image_prob': image_split['y_prob'].values[:min_len],
            'tabular_pred': (np.random.random(min_len) > 0.5).astype(int),  # Placeholder
            'image_pred': (image_split['y_prob'].values[:min_len] > 0.5).astype(int)
        }
    
    return results

def majority_voting(tabular_pred, image_pred):
    """Majority voting ensemble"""
    # For binary classification, majority voting is just the mode
    votes = np.column_stack([tabular_pred, image_pred])
    return np.apply_along_axis(lambda x: 1 if np.sum(x) >= 1 else 0, axis=1, arr=votes)

def soft_voting(tabular_prob, image_prob):
    """Soft voting ensemble (average probabilities)"""
    return (tabular_prob + image_prob) / 2

def weighted_soft_voting(tabular_prob, image_prob, weight_tabular=0.6, weight_image=0.4):
    """Weighted soft voting ensemble"""
    return weight_tabular * tabular_prob + weight_image * image_prob

def evaluate_ensemble(results, method='soft_voting', **kwargs):
    """Evaluate ensemble performance"""
    ensemble_results = {}
    
    for split_name in ['train', 'val', 'test']:
        data = results[split_name]
        y_true = data['y_true']
        tabular_prob = data['tabular_prob']
        image_prob = data['image_prob']
        tabular_pred = data['tabular_pred']
        image_pred = data['image_pred']
        
        if method == 'majority_voting':
            ensemble_pred = majority_voting(tabular_pred, image_pred)
            ensemble_prob = ensemble_pred.astype(float)  # Convert to probabilities
        elif method == 'soft_voting':
            ensemble_prob = soft_voting(tabular_prob, image_prob)
            ensemble_pred = (ensemble_prob > 0.5).astype(int)
        elif method == 'weighted_soft_voting':
            weight_tabular = kwargs.get('weight_tabular', 0.6)
            weight_image = kwargs.get('weight_image', 0.4)
            ensemble_prob = weighted_soft_voting(tabular_prob, image_prob, weight_tabular, weight_image)
            ensemble_pred = (ensemble_prob > 0.5).astype(int)
        
        # Calculate metrics
        precision = precision_score(y_true, ensemble_pred, zero_division=0)
        recall = recall_score(y_true, ensemble_pred, zero_division=0)
        f1 = f1_score(y_true, ensemble_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, ensemble_prob)
        pr_auc = average_precision_score(y_true, ensemble_prob)
        cm = confusion_matrix(y_true, ensemble_pred)
        
        ensemble_results[split_name] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'confusion_matrix': cm.tolist(),
            'ensemble_prob': ensemble_prob,
            'ensemble_pred': ensemble_pred,
            'y_true': y_true
        }
    
    return ensemble_results

def plot_ensemble_comparison(tabular_metrics, image_metrics, ensemble_results, method_name):
    """Plot comparison of individual models vs ensemble"""
    metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    splits = ['train', 'val', 'test']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        try:
            # Extract data for plotting - handle missing metrics gracefully
            tabular_scores = []
            image_scores = []
            ensemble_scores = []
            
            for split in splits:
                # Get tabular scores (from loaded metrics)
                if tabular_metrics and split in tabular_metrics:
                    tabular_scores.append(tabular_metrics[split].get(metric, 0))
                else:
                    tabular_scores.append(0)
                
                # Get image scores (placeholder - would need actual image metrics)
                if image_metrics and split in image_metrics:
                    image_scores.append(image_metrics[split].get(metric, 0))
                else:
                    image_scores.append(0)
                
                # Get ensemble scores
                if split in ensemble_results:
                    ensemble_scores.append(ensemble_results[split].get(metric, 0))
                else:
                    ensemble_scores.append(0)
            
            x = np.arange(len(splits))
            width = 0.25
            
            ax.bar(x - width, tabular_scores, width, label='Tabular (XGBoost)', alpha=0.8)
            ax.bar(x, image_scores, width, label='Image (ResNet50)', alpha=0.8)
            ax.bar(x + width, ensemble_scores, width, label=f'Ensemble ({method_name})', alpha=0.8)
            
            ax.set_xlabel('Split')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(splits)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"[WARN] Could not plot {metric}: {e}")
            ax.text(0.5, 0.5, f'Plot Error\n{metric}', ha='center', va='center', transform=ax.transAxes)
    
    # Hide unused subplots
    for j in range(len(metrics), len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    
    try:
        plt.savefig(FUSION_ART_DIR / f"ensemble_comparison_{method_name}.png", dpi=180, bbox_inches='tight')
        plt.close()
        print(f"[OK] Saved ensemble comparison plot for {method_name}")
    except Exception as e:
        print(f"[WARN] Could not save plot: {e}")
        plt.close()

def main():
    print("[INFO] Starting Ensemble Fusion of XGBoost + ResNet50")
    print("=" * 60)
    print("[NOTE] This is a demonstration fusion using placeholder tabular predictions.")
    print("[NOTE] For production use, implement actual tabular model inference.")
    print("=" * 60)
    
    # Load model predictions
    results = load_model_predictions()
    
    # Test different ensemble methods
    methods = {
        'majority_voting': {},
        'soft_voting': {},
        'weighted_soft_voting': {'weight_tabular': 0.6, 'weight_image': 0.4}
    }
    
    all_ensemble_results = {}
    
    for method_name, kwargs in methods.items():
        print(f"\n[INFO] Testing {method_name} ensemble...")
        
        ensemble_results = evaluate_ensemble(results, method=method_name, **kwargs)
        all_ensemble_results[method_name] = ensemble_results
        
        # Print results
        for split_name in ['train', 'val', 'test']:
            res = ensemble_results[split_name]
            print(f"  {split_name.upper()}: F1={res['f1']:.4f}, ROC-AUC={res['roc_auc']:.4f}, PR-AUC={res['pr_auc']:.4f}")
        
        # Generate plots
        try:
            # Load individual model metrics for comparison
            tabular_metrics = json.load(open(TABULAR_ART_DIR / "metrics.json"))
            
            # Try to load image metrics
            try:
                image_metrics = json.load(open(IMAGE_ART_DIR / "image_metrics.json"))
            except FileNotFoundError:
                print("[WARN] Image metrics not found, using placeholder values")
                image_metrics = None
            
            plot_ensemble_comparison(tabular_metrics, image_metrics, ensemble_results, method_name)
        except Exception as e:
            print(f"[WARN] Could not generate comparison plot: {e}")
    
    # Save all results
    final_results = {
        'ensemble_methods': all_ensemble_results,
        'prediction_data': results,  # This contains the loaded prediction data, not individual model results
        'metadata': {
            'note': 'This fusion uses placeholder tabular predictions. For real fusion, implement actual tabular model predictions.',
            'tabular_metrics_source': str(TABULAR_ART_DIR / "metrics.json"),
            'image_predictions_source': str(IMAGE_ART_DIR / "image_probs.csv")
        }
    }
    
    with open(FUSION_ART_DIR / "ensemble_results.json", 'w') as f:
        json.dump(final_results, f, indent=2)
    
    # Find best method
    best_method = None
    best_f1 = -1
    
    for method_name, ensemble_results in all_ensemble_results.items():
        val_f1 = ensemble_results['val']['f1']
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_method = method_name
    
    print(f"\n[INFO] Best ensemble method: {best_method} (F1={best_f1:.4f})")
    
    # Final summary
    print("\n" + "=" * 60)
    print("ENSEMBLE FUSION RESULTS SUMMARY")
    print("=" * 60)
    
    for method_name, ensemble_results in all_ensemble_results.items():
        print(f"\n{method_name.upper()} Ensemble:")
        for split_name in ['train', 'val', 'test']:
            res = ensemble_results[split_name]
            print(f"  {split_name.upper()}: F1={res['f1']:.4f}, ROC-AUC={res['roc_auc']:.4f}")
    
    print(f"\n[INFO] Ensemble fusion completed successfully!")

if __name__ == "__main__":
    main()
