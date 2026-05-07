# scripts/train_image_resnet.py
import json
import os
import warnings
from pathlib import Path
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.transforms import functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve
)
from sklearn.calibration import calibration_curve
from PIL import Image
import cv2

warnings.filterwarnings('ignore')

# Configuration
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts" / "image"
ART_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_INDEX_CSV = DATA_DIR / "image_index.csv"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Training parameters
BATCH_SIZE = 16
LEARNING_RATE_HEAD = 1e-4
LEARNING_RATE_BACKBONE = 2e-5
EPOCHS_HEAD_ONLY = 5
EPOCHS_FULL = 10
EARLY_STOPPING_PATIENCE = 5
IMG_SIZE = 224

print(f"[INFO] Using device: {DEVICE}")

class FraudImageDataset(Dataset):
    """Custom dataset for fraud detection images"""
    
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = ROOT / row['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            
        # Get label
        label = torch.tensor(row['label'], dtype=torch.float32)
        
        return image, label, row['image_path']

def get_transforms():
    """Get training and validation transforms"""
    
    # Training transforms (with augmentation)
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation/Test transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_stratified_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15):
    """Create stratified train/val/test splits"""
    from sklearn.model_selection import train_test_split
    
    # First split: train+val vs test
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df['label'], random_state=42
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)  # Adjust for the remaining data
    train, val = train_test_split(
        train_val, test_size=val_size_adjusted, stratify=train_val['label'], random_state=42
    )
    
    return train, val, test

class ResNetFraudClassifier(nn.Module):
    """ResNet50-based fraud classifier with embedding extraction capability"""
    
    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        super(ResNetFraudClassifier, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Remove the original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, num_classes)
        )
        
        # For embedding extraction
        self.embedding_size = 2048
        
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        features = features.view(features.size(0), -1)  # Flatten
        
        # Classification
        logits = self.classifier[2](features)  # Skip pooling and flatten
        
        return logits, features
    
    def extract_embeddings(self, x):
        """Extract 2048-D embeddings"""
        with torch.no_grad():
            features = self.backbone(x)
            features = features.view(features.size(0), -1)
        return features

def compute_pos_weight(df_train: pd.DataFrame) -> float:
    """Compute positive weight for BCE loss"""
    pos_count = df_train['label'].sum()
    neg_count = len(df_train) - pos_count
    return neg_count / max(pos_count, 1)

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels, _ in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits, _ = model(images)
        loss = criterion(logits.squeeze(), labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        predicted = (torch.sigmoid(logits.squeeze()) > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            logits, _ = model(images)
            loss = criterion(logits.squeeze(), labels)
            
            running_loss += loss.item()
            probs = torch.sigmoid(logits.squeeze())
            
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    predictions = (all_probs > 0.5).astype(int)
    precision = precision_score(all_labels, predictions, zero_division=0)
    recall = recall_score(all_labels, predictions, zero_division=0)
    f1 = f1_score(all_labels, predictions, zero_division=0)
    roc_auc = roc_auc_score(all_labels, all_probs)
    pr_auc = average_precision_score(all_labels, all_probs)
    
    return epoch_loss, precision, recall, f1, roc_auc, pr_auc, all_probs, all_labels

def find_best_threshold(y_true, y_prob):
    """Find best threshold for F1 score"""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_f1, best_t = -1, 0.5
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    
    return float(best_t), float(best_f1)

class GradCAM:
    """Grad-CAM implementation for model interpretability"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    
    def generate_cam(self, input_tensor, class_idx=None):
        """Generate Grad-CAM heatmap"""
        # Forward pass
        logits, _ = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = logits.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        logits[0, class_idx].backward(retain_graph=True)
        
        # Generate CAM
        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        cam = np.maximum(cam, 0)
        cam = cam / cam.max() if cam.max() > 0 else cam
        
        return cam

def plot_gradcam_samples(model, dataloader, device, num_samples=9):
    """Plot Grad-CAM samples for different prediction types"""
    model.eval()
    
    # Get target layer (last conv layer) - fix for ResNet50 architecture
    try:
        # Create a full ResNet50 to access the correct layer structure
        full_resnet = models.resnet50(pretrained=False)
        
        # Copy the weights from our model's backbone to the full model
        # Our backbone is: nn.Sequential(*list(resnet.children())[:-1])
        # So we need to map back to the original structure
        
        # The target layer should be the last convolutional layer in layer4
        target_layer = full_resnet.layer4[-1].conv3
        
        # However, since our model's backbone is a Sequential, we need to find the equivalent
        # The backbone contains: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]
        # layer4 should be at index -1 (last layer before avgpool was removed)
        if len(model.backbone) >= 8:  # Ensure we have enough layers
            layer4 = model.backbone[-1]  # This should be layer4
            if hasattr(layer4, '__getitem__') and len(layer4) > 0:
                last_block = layer4[-1]  # Last block in layer4
                if hasattr(last_block, 'conv3'):
                    target_layer = last_block.conv3
                else:
                    print("[WARN] Could not find conv3 in last block, using layer4 itself")
                    target_layer = layer4
            else:
                print("[WARN] layer4 is not subscriptable, using it directly")
                target_layer = layer4
        else:
            print("[WARN] Backbone doesn't have expected structure, using fallback")
            target_layer = full_resnet.layer4[-1].conv3
            
    except Exception as e:
        print(f"[WARN] Could not set up Grad-CAM target layer: {e}")
        print("[INFO] Skipping Grad-CAM visualization")
        return
    
    try:
        gradcam = GradCAM(model, target_layer)
    except Exception as e:
        print(f"[WARN] Could not initialize Grad-CAM: {e}")
        print("[INFO] Skipping Grad-CAM visualization")
        return
    
    # Collect samples
    tp_samples = []  # True Positives
    fp_samples = []  # False Positives  
    fn_samples = []  # False Negatives
    tn_samples = []  # True Negatives
    
    with torch.no_grad():
        for images, labels, paths in dataloader:
            images = images.to(device)
            labels = labels.cpu().numpy()
            
            logits, _ = model(images)
            probs = torch.sigmoid(logits.squeeze()).cpu().numpy()
            predictions = (probs > 0.5).astype(int)
            
            for i in range(len(images)):
                true_label = labels[i]
                pred_label = predictions[i]
                prob = probs[i]
                
                sample = {
                    'image': images[i:i+1],
                    'true_label': true_label,
                    'pred_label': pred_label,
                    'prob': prob,
                    'path': paths[i]
                }
                
                if true_label == 1 and pred_label == 1:
                    tp_samples.append(sample)
                elif true_label == 0 and pred_label == 1:
                    fp_samples.append(sample)
                elif true_label == 1 and pred_label == 0:
                    fn_samples.append(sample)
                else:
                    tn_samples.append(sample)
    
    # Plot samples
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    sample_types = [
        ('True Positives (Fraud)', tp_samples[:3]),
        ('False Positives', fp_samples[:3]),
        ('False Negatives', fn_samples[:3])
    ]
    
    idx = 0
    for title, samples in sample_types:
        for i, sample in enumerate(samples):
            if idx >= 9:
                break
                
            # Generate Grad-CAM
            cam = gradcam.generate_cam(sample['image'])
            
            # Plot original image
            img = sample['image'][0].cpu().permute(1, 2, 0)
            img = img * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])
            img = torch.clamp(img, 0, 1)
            
            axes[idx].imshow(img)
            axes[idx].set_title(f"{title}\nTrue: {sample['true_label']}, Pred: {sample['pred_label']}\nProb: {sample['prob']:.3f}")
            axes[idx].axis('off')
            
            # Overlay Grad-CAM
            cam_resized = cv2.resize(cam, (224, 224))
            axes[idx].imshow(cam_resized, alpha=0.5, cmap='jet')
            
            idx += 1
    
    # Hide unused subplots
    for i in range(idx, 9):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(ART_DIR / "gradcam_samples.png", dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved Grad-CAM samples to gradcam_samples.png")

def plot_calibration_curve(y_true, y_prob, bins=10):
    """Plot calibration curve"""
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=bins
    )
    
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ART_DIR / "calibration_curve.png", dpi=180)
    plt.close()
    print(f"[OK] Saved calibration curve to calibration_curve.png")

def main():
    print("[INFO] Loading image index...")
    df = pd.read_csv(IMAGE_INDEX_CSV)
    print(f"[INFO] Loaded {len(df)} images")
    print(f"[INFO] Fraud images: {df['label'].sum()}")
    print(f"[INFO] Non-fraud images: {len(df) - df['label'].sum()}")
    
    # Create stratified splits
    print("[INFO] Creating stratified splits...")
    df_train, df_val, df_test = create_stratified_splits(df)
    
    print(f"[INFO] Train: {len(df_train)} ({df_train['label'].mean():.3f} fraud)")
    print(f"[INFO] Val: {len(df_val)} ({df_val['label'].mean():.3f} fraud)")
    print(f"[INFO] Test: {len(df_test)} ({df_test['label'].mean():.3f} fraud)")
    
    # Get transforms
    train_transform, val_transform = get_transforms()
    
    # Create datasets
    train_dataset = FraudImageDataset(df_train, train_transform)
    val_dataset = FraudImageDataset(df_val, val_transform)
    test_dataset = FraudImageDataset(df_test, val_transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Create model
    print("[INFO] Creating ResNet50 model...")
    model = ResNetFraudClassifier(num_classes=1, pretrained=True).to(DEVICE)
    
    # Compute positive weight for loss
    pos_weight = compute_pos_weight(df_train)
    print(f"[INFO] Positive weight for loss: {pos_weight:.3f}")
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(DEVICE))
    
    # Training phases
    print("[INFO] Phase 1: Training head only...")
    
    # Freeze backbone
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    optimizer = optim.AdamW(model.classifier.parameters(), lr=LEARNING_RATE_HEAD)
    
    best_val_pr_auc = 0
    patience_counter = 0
    
    for epoch in range(EPOCHS_HEAD_ONLY):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, precision, recall, f1, roc_auc, pr_auc, val_probs, val_labels = validate_epoch(
            model, val_loader, criterion, DEVICE
        )
        
        print(f"Epoch {epoch+1}/{EPOCHS_HEAD_ONLY}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val PR-AUC: {pr_auc:.4f}")
        
        # Early stopping
        if pr_auc > best_val_pr_auc:
            best_val_pr_auc = pr_auc
            patience_counter = 0
            torch.save(model.state_dict(), ART_DIR / "best_model.pth")
        else:
            patience_counter += 1
            
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"[INFO] Early stopping at epoch {epoch+1}")
            break
    
    print("[INFO] Phase 2: Fine-tuning backbone...")
    
    # Unfreeze last two blocks
    for param in model.backbone[-2:].parameters():
        param.requires_grad = True
    
    optimizer = optim.AdamW([
        {'params': model.classifier.parameters(), 'lr': LEARNING_RATE_HEAD},
        {'params': model.backbone[-2:].parameters(), 'lr': LEARNING_RATE_BACKBONE}
    ])
    
    for epoch in range(EPOCHS_FULL):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, precision, recall, f1, roc_auc, pr_auc, val_probs, val_labels = validate_epoch(
            model, val_loader, criterion, DEVICE
        )
        
        print(f"Epoch {epoch+1}/{EPOCHS_FULL}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val PR-AUC: {pr_auc:.4f}")
        
        # Early stopping
        if pr_auc > best_val_pr_auc:
            best_val_pr_auc = pr_auc
            patience_counter = 0
            torch.save(model.state_dict(), ART_DIR / "best_model.pth")
        else:
            patience_counter += 1
            
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"[INFO] Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    print("[INFO] Loading best model...")
    model.load_state_dict(torch.load(ART_DIR / "best_model.pth"))
    
    # Final evaluation
    print("[INFO] Final evaluation...")
    
    # Evaluate on all splits
    splits = {
        'train': (train_loader, df_train),
        'val': (val_loader, df_val),
        'test': (test_loader, df_test)
    }
    
    all_results = {}
    all_probs_df = []
    
    for split_name, (loader, df_split) in splits.items():
        model.eval()
        all_probs = []
        all_labels = []
        all_paths = []
        all_embeddings = []
        
        with torch.no_grad():
            for images, labels, paths in loader:
                images = images.to(DEVICE)
                labels = labels.cpu().numpy()
                
                logits, embeddings = model(images)
                probs = torch.sigmoid(logits.squeeze()).cpu().numpy()
                
                all_probs.extend(probs)
                all_labels.extend(labels)
                all_paths.extend(paths)
                all_embeddings.extend(embeddings.cpu().numpy())
        
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        # Find best threshold on validation
        if split_name == 'val':
            best_threshold, best_f1 = find_best_threshold(all_labels, all_probs)
            print(f"[INFO] Best threshold: {best_threshold:.3f} (F1={best_f1:.4f})")
        else:
            best_threshold = 0.5
        
        # Calculate metrics
        predictions = (all_probs >= best_threshold).astype(int)
        precision = precision_score(all_labels, predictions, zero_division=0)
        recall = recall_score(all_labels, predictions, zero_division=0)
        f1 = f1_score(all_labels, predictions, zero_division=0)
        roc_auc = roc_auc_score(all_labels, all_probs)
        pr_auc = average_precision_score(all_labels, all_probs)
        
        results = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'threshold': best_threshold,
            'confusion_matrix': confusion_matrix(all_labels, predictions).tolist()
        }
        
        all_results[split_name] = results
        
        # Save probabilities and embeddings
        split_df = pd.DataFrame({
            'image_path': all_paths,
            'split': split_name,
            'y_true': all_labels,
            'y_prob': all_probs
        })
        all_probs_df.append(split_df)
        
        print(f"[INFO] {split_name.upper()} Results:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC: {pr_auc:.4f}")
    
    # Save results
    print("[INFO] Saving results...")
    
    # Save metrics
    with open(ART_DIR / "image_metrics.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Save probabilities
    all_probs_df = pd.concat(all_probs_df, ignore_index=True)
    all_probs_df.to_csv(ART_DIR / "image_probs.csv", index=False)
    
    # Save embeddings
    np.save(ART_DIR / "image_embeddings.npy", np.array(all_embeddings))
    
    # Save model
    torch.save(model.state_dict(), ART_DIR / "image_model.pth")
    
    # Generate visualizations
    print("[INFO] Generating visualizations...")
    
    # Grad-CAM samples
    try:
        plot_gradcam_samples(model, test_loader, DEVICE)
    except Exception as e:
        print(f"[WARN] Grad-CAM visualization failed: {e}")
        print("[INFO] Continuing without Grad-CAM visualization")
    
    # Calibration curve
    try:
        # Get validation data from the DataFrame
        val_data = all_probs_df[1]  # Index 1 should be validation data
        plot_calibration_curve(val_data['y_true'], val_data['y_prob'])
    except Exception as e:
        print(f"[WARN] Calibration curve visualization failed: {e}")
        print("[INFO] Continuing without calibration curve")
    
    print("[DONE] Image-only ResNet50 training completed!")
    print(f"[INFO] Best validation PR-AUC: {best_val_pr_auc:.4f}")
    print(f"[INFO] Test F1: {all_results['test']['f1']:.4f}")
    print(f"[INFO] Test ROC-AUC: {all_results['test']['roc_auc']:.4f}")

if __name__ == "__main__":
    main()

