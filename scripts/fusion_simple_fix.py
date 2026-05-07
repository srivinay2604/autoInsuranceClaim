#!/usr/bin/env python3
"""
Simple Fusion Fix - Quick solution for the KeyError issue
This is a minimal working version of the fusion script
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix
)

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
    
    return tabular_metrics, image_probs_df, {'train': train_df, 'val': val_df, 'test': test_df}

def simple_fusion_demo():
    """Simple fusion demonstration"""
    print("[INFO] Running simple fusion demonstration...")
    
    tabular_metrics, image_probs_df, tabular_data = load_model_predictions()
    
    results = {}
    
    for split_name in ['train', 'val', 'test']:
        print(f"\n[INFO] Processing {split_name} split...")
        
        # Get image predictions for this split
        image_split = image_probs_df[image_probs_df['split'] == split_name]
        tabular_df = tabular_data[split_name]
        
        if len(image_split) == 0:
            print(f"[WARN] No image predictions found for {split_name} split")
            continue
        
        # Use a sample for demonstration
        sample_size = min(100, len(image_split), len(tabular_df))
        
        # Get ground truth
        y_true = tabular_df['fraud_label'].values[:sample_size]
        
        # Get image predictions
        image_probs = image_split['y_prob'].values[:sample_size]
        
        # Simulate tabular predictions (placeholder)
        # In real implementation, you would run the tabular model on the same samples
        tabular_probs = np.random.beta(2, 5, sample_size)  # Placeholder
        
        # Simple fusion methods
        fusion_methods = {
            'simple_average': (tabular_probs + image_probs) / 2,
            'weighted_average': 0.6 * tabular_probs + 0.4 * image_probs,
            'conservative': np.maximum(tabular_probs, image_probs)
        }
        
        split_results = {}
        
        for method_name, fusion_probs in fusion_methods.items():
            fusion_preds = (fusion_probs > 0.5).astype(int)
            
            split_results[method_name] = {
                'precision': precision_score(y_true, fusion_preds, zero_division=0),
                'recall': recall_score(y_true, fusion_preds, zero_division=0),
                'f1': f1_score(y_true, fusion_preds, zero_division=0),
                'roc_auc': roc_auc_score(y_true, fusion_probs),
                'pr_auc': average_precision_score(y_true, fusion_probs)
            }
            
            print(f"  {method_name.upper()}: F1={split_results[method_name]['f1']:.4f}, "
                  f"ROC-AUC={split_results[method_name]['roc_auc']:.4f}")
        
        results[split_name] = split_results
    
    return results

def main():
    """Main execution function"""
    print("🔧 Simple Fusion Fix - Demonstration")
    print("=" * 50)
    print("[NOTE] This is a simplified fusion using placeholder tabular predictions.")
    print("[NOTE] For real fusion, use fusion_real.py instead.")
    print("=" * 50)
    
    try:
        results = simple_fusion_demo()
        
        # Save results
        with open(FUSION_ART_DIR / "simple_fusion_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n[OK] Results saved to {FUSION_ART_DIR / 'simple_fusion_results.json'}")
        print("[DONE] Simple fusion completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Fusion failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()