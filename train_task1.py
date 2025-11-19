"""
Unified Task 1 Trainer - Standalone Version
Supports Multiple Model Architectures: DARNet, STANet, EEG-TCNTransformer, DBPNet
Features: Enhanced features (PSD, Wavelet, PLI, Covariance) or preprocessed data
"""

import sys
import os
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datetime import datetime
import copy
from pathlib import Path

# Add local directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, 'eeg-aad-challenge2026-task1-baselines-master'))
sys.path.insert(0, os.path.join(current_dir, 'models'))
sys.path.insert(0, os.path.join(current_dir, 'DBPNet'))
sys.path.insert(0, current_dir)

def train_model(args):
    print("=" * 80)
    print(f"Task 1 Training: {args.model_name}")
    print(f"Enhanced Features: {args.use_enhanced_features}")
    print(f"Validation Subjects: {args.val_ids}")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"GPU Count: {torch.cuda.device_count()}")
    print("=" * 80)

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # EEG parameters
    args.n_channels = 32
    args.sample_len = 128
    args.fs = 128
    args.n_classes = 2

    # Training parameters
    args.batch_size = 32 if args.model_name == 'DBPNet' else 128
    args.start_time = datetime.now().strftime(f"%Y%m%d_%H%M%S")
    model_suffix = "_enhanced_model" if args.use_enhanced_model else ("_enhanced" if args.use_enhanced_features else "")
    args.model_save_path = os.path.join(args.output_dir, "task1", "models", f"{args.model_name}{model_suffix}", args.start_time)
    os.makedirs(args.model_save_path, exist_ok=True)

    # Data paths
    base_path = Path(args.data_dir)
    if args.use_enhanced_features:
        data_path = base_path / "EEG-AAD_audio_visual/features_enhanced/data/"
        label_path = base_path / "EEG-AAD_audio_visual/features_enhanced/label/"
    else:
        data_path = base_path / "EEG-AAD_audio_visual/preprocessed/data/"
        label_path = base_path / "EEG-AAD_audio_visual/preprocessed/label/"

    # Subject IDs (S1-S30 for Task 1)
    sub_ids = list(range(1, 31))
    train_ids = [sid for sid in sub_ids if sid not in args.val_ids]

    # ====================================================================
    # Data Loading
    # ====================================================================
    print("\nLoading Data...")

    if args.use_enhanced_model:
        from data_preprocessing import load_enhanced_features, prepare_enhanced_data_for_training
        
        features_list, labels_list = load_enhanced_features(str(data_path), sub_ids)
        
        model_type_map = {
            'DARNet': 'darnet_enhanced',
            'STANet': 'stanet_enhanced',
            'EEGTCNTransformer': 'tcn_transformer_enhanced',
            'DBPNet': 'dbpnet_enhanced'
        }
        enhanced_model_type = model_type_map[args.model_name]
        
        data_dict = prepare_enhanced_data_for_training(
            features_list, labels_list, sub_ids, train_ids, args.val_ids, enhanced_model_type
        )
        train_dataset = data_dict['train']
        val_dataset = data_dict['val']

    elif args.use_enhanced_features:
        from data_preprocessing import load_enhanced_features, prepare_data_for_model
        
        features_list, labels_list = load_enhanced_features(str(data_path), sub_ids)
        
        if args.model_name == 'DBPNet':
            model_type = 'dbpnet'
        elif args.model_name in ['EEGTCNTransformer', 'STANet']:
            model_type = 'tcn_transformer'
        else:
            model_type = 'darnet'
            
        data_dict = prepare_data_for_model(
            features_list, labels_list, model_type,
            sub_ids, train_ids, args.val_ids, args.fs
        )
        
        if args.model_name == 'DBPNet':
            from data_preprocessing import EnhancedEEGDataset
            train_dataset = EnhancedEEGDataset(data_dict['train'], data_dict['train']['labels'], 'dbpnet')
            val_dataset = EnhancedEEGDataset(data_dict['val'], data_dict['val']['labels'], 'dbpnet')
        else:
            from utils import CustomDatasets
            train_dataset = CustomDatasets(data_dict['train']['data'], data_dict['train']['labels'])
            val_dataset = CustomDatasets(data_dict['val']['data'], data_dict['val']['labels'])

    else:
        from utils import getData, CustomDatasets
        
        # Mock args for getData
        class DataArgs: pass
        data_args = DataArgs()
        data_args.data_path = str(data_path)
        data_args.label_path = str(label_path)
        
        seq_alldata, alllabel = getData(data_args, sub_ids)
        
        tempt_data, tempt_label = copy.deepcopy(seq_alldata), copy.deepcopy(alllabel)
        
        val_data, val_labels = [], []
        val_index = [sub_ids.index(vid) for vid in args.val_ids]
        for idx in sorted(val_index, reverse=True):
            val_data.append(tempt_data[idx])
            val_labels.append(tempt_label[idx])
            
        train_data = [seq for idx, seq in enumerate(tempt_data) if sub_ids[idx] in train_ids]
        train_labels = [lbl for idx, lbl in enumerate(tempt_label) if sub_ids[idx] in train_ids]
        
        train_data = np.concatenate(train_data, axis=0)
        train_labels = np.concatenate(train_labels, axis=0).flatten()
        val_data = np.concatenate(val_data, axis=0)
        val_labels = np.concatenate(val_labels, axis=0).flatten()
        
        train_data = np.squeeze(train_data)
        val_data = np.squeeze(val_data)
        train_labels = train_labels.reshape(-1, 1)
        val_labels = val_labels.reshape(-1, 1)
        
        train_dataset = CustomDatasets(train_data, train_labels)
        val_dataset = CustomDatasets(val_data, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, drop_last=True, num_workers=4)

    # ====================================================================
    # Initialize Model
    # ====================================================================
    print(f"\nInitializing {args.model_name}...")
    
    if args.use_enhanced_model:
        from enhanced_models import DARNetEnhanced, STANetEnhanced, EEGTCNTransformerEnhanced, DBPNetEnhanced
        if args.model_name == 'DARNet':
            model = DARNetEnhanced(n_channels=args.n_channels)
        elif args.model_name == 'STANet':
            model = STANetEnhanced(n_channels=args.n_channels, sample_len=args.sample_len, n_classes=args.n_classes)
        elif args.model_name == 'EEGTCNTransformer':
            model = EEGTCNTransformerEnhanced(n_channels=args.n_channels, n_classes=args.n_classes)
        elif args.model_name == 'DBPNet':
            model = DBPNetEnhanced(n_channels=args.n_channels)
    else:
        if args.model_name == 'DARNet':
            from model_module import DARNet
            model = DARNet(args.n_channels)
        elif args.model_name == 'STANet':
            from stanet_pytorch import STANet
            model = STANet(n_channels=args.n_channels, sample_len=args.sample_len, n_classes=args.n_classes,
                          cnn_kernel_num=5, cnn_block_len=4, sa_kq=50, dropout=0.5,
                          use_spatial_attn=True, use_temporal_attn=True)
        elif args.model_name == 'EEGTCNTransformer':
            from eeg_tcn_transformer import EEGTCNTransformer
            model = EEGTCNTransformer(n_channels=args.n_channels, n_classes=args.n_classes,
                                     n_features=64, temporal_kernels=[3, 5, 7], n_transformer_layers=4,
                                     n_heads=8, d_ff=256, tcn_channels=[64, 64, 32], dropout=0.2)
        elif args.model_name == 'DBPNet':
            from dbpnet import DBPNet
            model = DBPNet(in_channels=args.n_channels)

    # Multi-GPU Support
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
    
    model = model.cuda()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.5)

    # ====================================================================
    # Training Loop
    # ====================================================================
    print("\nTraining Started")
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.max_epoch + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_data in train_loader:
            # Move data to GPU
            batch_data = [d.cuda().float() if d.dtype==torch.float32 else d.cuda() for d in batch_data]
            
            if args.use_enhanced_model:
                if args.model_name == 'DARNet':
                    eeg, pli, cov_flat, channel_feat, labels = batch_data
                    outputs = model(eeg, pli, cov_flat, channel_feat)
                elif args.model_name == 'STANet':
                    eeg, pli, cov_log, channel_feat, labels = batch_data
                    outputs = model(eeg, pli, cov_log, channel_feat)
                elif args.model_name == 'EEGTCNTransformer':
                    eeg, pli_adj, cov_log, channel_feat, labels = batch_data
                    outputs = model(eeg, pli_adj, cov_log, channel_feat)
                elif args.model_name == 'DBPNet':
                    eeg, freq_images, pli_adj, cov_log, labels = batch_data
                    outputs = model(eeg, freq_images, pli_adj, cov_log)
            elif args.model_name == 'DBPNet':
                temporal, frequency, labels = batch_data
                outputs = model(temporal, frequency)
            else:
                data, labels = batch_data
                outputs = model(data)

            labels = labels.squeeze(-1).long()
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
            for batch_data in val_loader:
                batch_data = [d.cuda().float() if d.dtype==torch.float32 else d.cuda() for d in batch_data]
                
                if args.use_enhanced_model:
                    if args.model_name == 'DARNet':
                        eeg, pli, cov_flat, channel_feat, labels = batch_data
                        outputs = model(eeg, pli, cov_flat, channel_feat)
                    elif args.model_name == 'STANet':
                        eeg, pli, cov_log, channel_feat, labels = batch_data
                        outputs = model(eeg, pli, cov_log, channel_feat)
                    elif args.model_name == 'EEGTCNTransformer':
                        eeg, pli_adj, cov_log, channel_feat, labels = batch_data
                        outputs = model(eeg, pli_adj, cov_log, channel_feat)
                    elif args.model_name == 'DBPNet':
                        eeg, freq_images, pli_adj, cov_log, labels = batch_data
                        outputs = model(eeg, freq_images, pli_adj, cov_log)
                elif args.model_name == 'DBPNet':
                    temporal, frequency, labels = batch_data
                    outputs = model(temporal, frequency)
                else:
                    data, labels = batch_data
                    outputs = model(data)

                labels = labels.squeeze(-1).long()
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total * 100
        avg_val_loss = val_loss / val_total
        scheduler.step()

        print(f"Epoch [{epoch:3d}/{args.max_epoch}] | Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_dict = {
                'epoch': epoch,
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

    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="DARNet", choices=["DARNet", "STANet", "EEGTCNTransformer", "DBPNet"])
    parser.add_argument("--val_ids", type=str, default="1,2,3,6", help="Comma-separated validation subject IDs")
    parser.add_argument("--use_enhanced_features", action="store_true")
    parser.add_argument("--use_enhanced_model", action="store_true")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=3e-4)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    
    args = parser.parse_args()
    args.val_ids = [int(x) for x in args.val_ids.split(",")]
    
    train_model(args)
