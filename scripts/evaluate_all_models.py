# scripts/evaluate_all_models.py
"""
Comprehensive evaluation script comparing:
1. Tabular-only (XGBoost)
2. Image-only (ResNet50) 
3. Simple Fusion (Weighted Average)
4. Ensemble Fusion (Voting)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
ROOT = Path(__file__).resolve().parents[1]
TABULAR_ART_DIR = ROOT / "artifacts" / "tabular"
IMAGE_ART_DIR = ROOT / "artifacts" / "image"
FUSION_ART_DIR = ROOT / "artifacts" / "fusion"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def load_all_results():
    """Load results from all models"""
    print("[INFO] Loading results from all models...")
    
    results = {}
    
    # Load tabular results
    try:
        with open(TABULAR_ART_DIR / "metrics.json", 'r') as f:
            results['tabular'] = json.load(f)
        print("[OK] Loaded tabular results")
    except FileNotFoundError:
        print("[WARN] Tabular results not found")
        results['tabular'] = None
    
    # Load image results
    try:
        with open(IMAGE_ART_DIR / "image_metrics.json", 'r') as f:
            results['image'] = json.load(f)
        print("[OK] Loaded image results")
    except FileNotFoundError:
        print("[WARN] Image results not found")
        results['image'] = None
    
    # Load fusion results
    try:
        with open(FUSION_ART_DIR / "fusion_results.json", 'r') as f:
            results['fusion'] = json.load(f)
        print("[OK] Loaded fusion results")
    except FileNotFoundError:
        print("[WARN] Fusion results not found")
        results['fusion'] = None
    
    # Load ensemble results
    try:
        with open(FUSION_ART_DIR / "ensemble_results.json", 'r') as f:
            results['ensemble'] = json.load(f)
        print("[OK] Loaded ensemble results")
    except FileNotFoundError:
        print("[WARN] Ensemble results not found")
        results['ensemble'] = None
    
    return results

def create_comparison_table(results):
    """Create comprehensive comparison table"""
    print("[INFO] Creating comparison table...")
    
    metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    splits = ['train', 'val', 'test']
    
    comparison_data = []
    
    for split in splits:
        for metric in metrics:
            row = {'split': split, 'metric': metric}
            
            # Tabular results
            if results['tabular'] and split in results['tabular']:
                row['tabular'] = results['tabular'][split].get(metric, 0.0)
            else:
                row['tabular'] = None
            
            # Image results
            if results['image'] and split in results['image']:
                row['image'] = results['image'][split].get(metric, 0.0)
            else:
                row['image'] = None
            
            # Fusion results
            if results['fusion'] and 'results' in results['fusion'] and split in results['fusion']['results']:
                row['fusion'] = results['fusion']['results'][split].get(metric, 0.0)
            else:
                row['fusion'] = None
            
            # Ensemble results (best method)
            if results['ensemble'] and 'methods' in results['ensemble']:
                best_method = None
                best_f1 = -1
                for method_name, method_results in results['ensemble']['methods'].items():
                    if split in method_results:
                        val_f1 = method_results['val'].get('f1', 0.0)
                        if val_f1 > best_f1:
                            best_f1 = val_f1
                            best_method = method_name
                
                if best_method and split in results['ensemble']['methods'][best_method]:
                    row['ensemble'] = results['ensemble']['methods'][best_method][split].get(metric, 0.0)
                else:
                    row['ensemble'] = None
            else:
                row['ensemble'] = None
            
            comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)

def plot_comprehensive_comparison(comparison_df):
    """Plot comprehensive comparison of all models"""
    print("[INFO] Creating comprehensive comparison plots...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    splits = ['train', 'val', 'test']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Filter data for this metric
        metric_data = comparison_df[comparison_df['metric'] == metric]
        
        # Create grouped bar chart
        x = np.arange(len(splits))
        width = 0.2
        
        tabular_scores = [metric_data[metric_data['split'] == split]['tabular'].iloc[0] 
                         if not metric_data[metric_data['split'] == split]['tabular'].isna().iloc[0] 
                         else 0 for split in splits]
        
        image_scores = [metric_data[metric_data['split'] == split]['image'].iloc[0] 
                       if not metric_data[metric_data['split'] == split]['image'].isna().iloc[0] 
                       else 0 for split in splits]
        
        fusion_scores = [metric_data[metric_data['split'] == split]['fusion'].iloc[0] 
                        if not metric_data[metric_data['split'] == split]['fusion'].isna().iloc[0] 
                        else 0 for split in splits]
        
        ensemble_scores = [metric_data[metric_data['split'] == split]['ensemble'].iloc[0] 
                          if not metric_data[metric_data['split'] == split]['ensemble'].isna().iloc[0] 
                          else 0 for split in splits]
        
        ax.bar(x - 1.5*width, tabular_scores, width, label='Tabular (XGBoost)', alpha=0.8)
        ax.bar(x - 0.5*width, image_scores, width, label='Image (ResNet50)', alpha=0.8)
        ax.bar(x + 0.5*width, fusion_scores, width, label='Fusion (Weighted)', alpha=0.8)
        ax.bar(x + 1.5*width, ensemble_scores, width, label='Ensemble (Voting)', alpha=0.8)
        
        ax.set_xlabel('Split')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set y-axis limits for better visualization
        ax.set_ylim(0, 1.1)
    
    # Hide the last subplot
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comprehensive_comparison.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved comprehensive comparison plot")

def plot_metric_heatmap(comparison_df):
    """Plot heatmap of metrics across models and splits"""
    print("[INFO] Creating metric heatmap...")
    
    # Pivot table for heatmap
    pivot_data = comparison_df.pivot_table(
        values=['tabular', 'image', 'fusion', 'ensemble'], 
        index=['split', 'metric'], 
        aggfunc='first'
    )
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': 'Score'})
    plt.title('Model Performance Heatmap')
    plt.xlabel('Model')
    plt.ylabel('Split & Metric')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metric_heatmap.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved metric heatmap")

def generate_summary_report(results, comparison_df):
    """Generate comprehensive summary report"""
    print("[INFO] Generating summary report...")
    
    report = []
    report.append("# Fraud Detection Model Comparison Report")
    report.append("=" * 50)
    report.append("")
    
    # Model availability
    report.append("## Model Availability")
    for model_name, model_results in results.items():
        if model_results:
            report.append(f"- ✅ {model_name.title()}: Available")
        else:
            report.append(f"- ❌ {model_name.title()}: Not available")
    report.append("")
    
    # Best performing model per metric
    report.append("## Best Performing Models")
    report.append("")
    
    for metric in ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
        metric_data = comparison_df[comparison_df['metric'] == metric]
        
        # Find best model for each split
        for split in ['train', 'val', 'test']:
            split_data = metric_data[metric_data['split'] == split]
            
            best_model = None
            best_score = -1
            
            for model in ['tabular', 'image', 'fusion', 'ensemble']:
                score = split_data[model].iloc[0]
                if not pd.isna(score) and score > best_score:
                    best_score = score
                    best_model = model
            
            if best_model:
                report.append(f"- **{metric.upper()}** ({split}): {best_model.title()} ({best_score:.4f})")
    
    report.append("")
    
    # Overall recommendations
    report.append("## Recommendations")
    report.append("")
    report.append("1. **For Production**: Use the model with highest validation F1 score")
    report.append("2. **For Interpretability**: Tabular models provide better feature importance")
    report.append("3. **For Robustness**: Ensemble methods typically perform better")
    report.append("4. **For Speed**: Single models are faster than fusion methods")
    report.append("")
    
    # Save report
    with open(RESULTS_DIR / "summary_report.md", 'w') as f:
        f.write('\n'.join(report))
    
    print(f"[OK] Saved summary report to summary_report.md")

def main():
    print("[INFO] Starting comprehensive model evaluation")
    print("=" * 60)
    
    # Load all results
    results = load_all_results()
    
    # Create comparison table
    comparison_df = create_comparison_table(results)
    
    # Save comparison table
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print(f"[OK] Saved comparison table to model_comparison.csv")
    
    # Generate visualizations
    plot_comprehensive_comparison(comparison_df)
    plot_metric_heatmap(comparison_df)
    
    # Generate summary report
    generate_summary_report(results, comparison_df)
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    
    # Find best model overall
    val_f1_scores = {}
    for model_name, model_results in results.items():
        if model_results and 'val' in model_results:
            if model_name == 'ensemble' and 'methods' in model_results:
                # Find best ensemble method
                best_method = None
                best_f1 = -1
                for method_name, method_results in model_results['methods'].items():
                    if 'val' in method_results:
                        f1 = method_results['val'].get('f1', 0.0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_method = method_name
                val_f1_scores[f"{model_name}_{best_method}"] = best_f1
            else:
                f1 = model_results['val'].get('f1', 0.0)
                val_f1_scores[model_name] = f1
    
    if val_f1_scores:
        best_model = max(val_f1_scores, key=val_f1_scores.get)
        best_f1 = val_f1_scores[best_model]
        print(f"\n🏆 Best Model: {best_model} (F1={best_f1:.4f})")
    
    print(f"\n[INFO] Comprehensive evaluation completed!")
    print(f"[INFO] Results saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
