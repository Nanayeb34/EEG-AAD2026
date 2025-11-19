"""
Unified Task 2 Trainer - Standalone Version
Cross-Session Domain Adaptation
Models: DARNet, STANet, EEGTCNTransformer, DBPNet
Features: Enhanced features + CSP transformation
"""

import sys
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datetime import datetime
from pathlib import Path
from mne.decoding import CSP

# Add local directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, 'eeg-aad-challenge2026-task2-baselines-master'))
sys.path.insert(0, os.path.join(current_dir, 'models'))
sys.path.insert(0, os.path.join(current_dir, 'DBPNet'))
sys.path.insert(0, current_dir)

def train_subject(args, subject_id):
    print("=" * 80)
    print(f"Task 2 Training: Subject {subject_id}, Model: {args.model_name}")
    print(f"Enhanced Features: {args.use_enhanced_features}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 80)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # EEG parameters
    args.n_channels = 32
    args.csp_components = 32
    args.sample_len = 128
    args.fs = 128
    args.n_classes = 2

    # Training parameters
    args.batch_size = 32 if args.model_name == 'DBPNet' else 128
    args.start_time = datetime.now().strftime(f"%Y%m%d_%H%M%S")
    feature_suffix = "_enhanced" if args.use_enhanced_features else ""
    args.model_save_path = os.path.join(args.output_dir, "task2", "models", f"{args.model_name}{feature_suffix}", f"S{subject_id}_{args.start_time}")
    os.makedirs(args.model_save_path, exist_ok=True)

    # Data paths
    base_path = Path(args.data_dir)
    if args.use_enhanced_features:
        source_data_path = base_path / "EEG-AAD_audio-only_part1/features_enhanced/data/"
        source_label_path = base_path / "EEG-AAD_audio-only_part1/features_enhanced/label/"
        target_data_path = base_path / "EEG-AAD_audio_visual/features_enhanced/data/"
        target_label_path = base_path / "EEG-AAD_audio_visual/features_enhanced/label/"
    else:
        source_data_path = base_path / "EEG-AAD_audio-only_part1/preprocessed/data/"
        source_label_path = base_path / "EEG-AAD_audio-only_part1/preprocessed/label/"
        target_data_path = base_path / "EEG-AAD_audio_visual/preprocessed/data/"
        target_label_path = base_path / "EEG-AAD_audio_visual/preprocessed/label/"

    # ====================================================================
    # Data Loading
    # ====================================================================
    print(f"\nLoading Data for Subject {subject_id}...")

    if args.use_enhanced_features:
        from data_preprocessing import load_enhanced_features
        
        # Load source (audio-only)
        source_features, source_labels = load_enhanced_features(str(source_data_path), [subject_id])
        source_data = np.array([f['eeg'] for f in source_features[0]])
        source_labels = source_labels[0].flatten()
        
        # Load target (audio-visual)
        target_features, target_labels = load_enhanced_features(str(target_data_path), [subject_id])
        target_data = np.array([f['eeg'] for f in target_features[0]])
        target_labels = target_labels[0].flatten()

    else:
        source_data = np.load(os.path.join(source_data_path, f"S{subject_id}.npy"))
        source_labels = np.load(os.path.join(source_label_path, f"S{subject_id}.npy")).flatten()
        target_data = np.load(os.path.join(target_data_path, f"S{subject_id}.npy"))
        target_labels = np.load(os.path.join(target_label_path, f"S{subject_id}.npy")).flatten()
        
        # Transpose to (trials, channels, timepoints)
        source_data = source_data.transpose(0, 2, 1)
        target_data = target_data.transpose(0, 2, 1)

    # ====================================================================
    # Apply CSP for Domain Adaptation
    # ====================================================================
    print("\nApplying CSP transformation...")
    
    # CSP expects (trials, timepoints, channels)
    source_data_t = source_data.transpose(0, 2, 1)
    target_data_t = target_data.transpose(0, 2, 1)
    
    csp = CSP(n_components=args.csp_components, reg=None, log=None, cov_est='concat', transform_into='csp_space', norm_trace=True)
    
    train_data = csp.fit_transform(source_data_t, source_labels)
    val_data = csp.transform(target_data_t)
    
    # Transpose back to (trials, channels, timepoints)
    train_data = train_data.transpose(0, 2, 1)
    val_data = val_data.transpose(0, 2, 1)
    
    train_labels = source_labels.reshape(-1, 1)
    val_labels = target_labels.reshape(-1, 1)

    # Create DataLoaders
    from utils import CustomDatasets
    train_dataset = CustomDatasets(train_data, train_labels)
    val_dataset = CustomDatasets(val_data, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=True, num_workers=4)

    # ====================================================================
    # Initialize Model
    # ====================================================================
    print(f"\nInitializing {args.model_name}...")
    
    if args.model_name == 'DARNet':
        from model_module import DARNet
        model = DARNet(args.csp_components)
    elif args.model_name == 'STANet':
        from stanet_pytorch import STANet
        model = STANet(n_channels=args.csp_components, sample_len=args.sample_len, n_classes=args.n_classes,
                      use_spatial_attn=True, use_temporal_attn=True)
    elif args.model_name == 'EEGTCNTransformer':
        from eeg_tcn_transformer import EEGTCNTransformer
        model = EEGTCNTransformer(n_channels=args.csp_components, n_classes=args.n_classes,
                                 n_features=64, temporal_kernels=[3, 5, 7], n_transformer_layers=4,
                                 n_heads=8, d_ff=256, tcn_channels=[64, 64, 32], dropout=0.2)
    elif args.model_name == 'DBPNet':
        from model_module import DARNet
        print("  Note: Using DARNet architecture for Task 2 (DBPNet requires frequency images)")
        model = DARNet(args.csp_components)
    
    # Multi-GPU Support
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    model = model.cuda()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    # ====================================================================
    # Training Loop
    # ====================================================================
    print("\nTraining Started")
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.max_epoch + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for data, labels in train_loader:
            data = data.cuda().float()
            labels = labels.cuda().squeeze(-1).long()
            
            outputs = model(data)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
        train_acc = train_correct / train_total * 100
        avg_train_loss = train_loss / train_total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for data, labels in val_loader:
                data = data.cuda().float()
                labels = labels.cuda().squeeze(-1).long()
                
                outputs = model(data)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * labels.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total * 100
        avg_val_loss = val_loss / val_total
        scheduler.step()

        if epoch % args.log_interval == 0 or epoch == 1:
            print(f"Epoch [{epoch:3d}/{args.max_epoch}] | Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_dict = {
                'epoch': epoch,
                'subject_id': subject_id,
                'model_state_dict': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc
            }
            torch.save(save_dict, os.path.join(args.model_save_path, "best_model.pt"))
            print(f"  ✓ Best model saved! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break
            
    print(f"Subject {subject_id} Complete! Best Val Acc: {best_val_acc:.2f}%")
    return best_val_acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="DARNet", choices=["DARNet", "STANet", "EEGTCNTransformer", "DBPNet"])
    parser.add_argument("--subjects", type=str, default="all", help="Comma-separated subject IDs or 'all'")
    parser.add_argument("--use_enhanced_features", action="store_true")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=3e-4)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--log_interval", type=int, default=10)
    
    args = parser.parse_args()
    
    if args.subjects == "all":
        subject_ids = list(range(1, 31))
    else:
        subject_ids = [int(x) for x in args.subjects.split(",")]
        
    results = []
    for sub_id in subject_ids:
        acc = train_subject(args, sub_id)
        results.append(acc)
        
    mean_acc = np.mean(results)
    std_acc = np.std(results)
    
    print("\n" + "=" * 80)
    print("TASK 2 TRAINING RESULT")
    print("=" * 80)
    print(f"Model: {args.model_name}")
    print(f"Mean Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    main()
