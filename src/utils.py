"""
Utility functions for fraud detection project.
Common helper functions used across the project.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def load_data(data_path):
    """
    Load data from CSV file.
    
    Args:
        data_path (str): Path to the CSV file
    
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    return pd.read_csv(data_path)

def save_data(data, output_path):
    """
    Save data to CSV file.
    
    Args:
        data (pd.DataFrame): Data to save
        output_path (str): Output file path
    """
    data.to_csv(output_path, index=False)
    print(f"Data saved to: {output_path}")

def plot_class_distribution(y, title="Class Distribution"):
    """
    Plot the distribution of classes.
    
    Args:
        y (array-like): Target labels
        title (str): Plot title
    """
    plt.figure(figsize=(8, 6))
    plt.hist(y, bins=len(np.unique(y)), alpha=0.7)
    plt.title(title)
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        class_names (list): Class names for display
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """
    Evaluate model performance.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        y_pred_proba (array-like): Predicted probabilities
    
    Returns:
        dict: Evaluation metrics
    """
    metrics = {}
    
    # Classification report
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics['classification_report'] = report
    
    # AUC score if probabilities are provided
    if y_pred_proba is not None:
        metrics['auc_score'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics

def create_directory_structure(base_path):
    """
    Create the standard directory structure for the project.
    
    Args:
        base_path (str): Base path for the project
    """
    directories = [
        'data/raw/tabular',
        'data/raw/images/Insurace-Fraud-Detection/train/Fraud',
        'data/raw/images/Insurace-Fraud-Detection/train/Non-Fraud',
        'data/processed',
        'scripts',
        'src',
        'models',
        'results'
    ]
    
    for directory in directories:
        Path(base_path).joinpath(directory).mkdir(parents=True, exist_ok=True)
    
    print("Directory structure created successfully!")

def get_project_path():
    """
    Get the project root path.
    
    Returns:
        Path: Project root path
    """
    return Path(__file__).parent.parent

