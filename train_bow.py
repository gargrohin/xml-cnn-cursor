"""
Training script for XML-CNN with bag-of-words features
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader_bow import (
    load_bow_data, 
    create_bow_dataloaders,
    get_feature_statistics
)
from model_bow import get_model
from metrics import precision_at_k, ndcg_at_k


def parse_args():
    parser = argparse.ArgumentParser(description='Train XML-CNN with BOW features')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/RCV1',
                        help='Data directory')
    parser.add_argument('--train_file', type=str, default='rcv1x_train.txt',
                        help='Training file name')
    parser.add_argument('--test_file', type=str, default='rcv1x_test.txt',
                        help='Test file name')
    parser.add_argument('--max_features', type=int, default=None,
                        help='Maximum number of features to use (None = use all)')
    
    # Model parameters
    parser.add_argument('--model_type', type=str, default='simple',
                        choices=['simple', 'cnn'], help='Model type')
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension')
    parser.add_argument('--num_filters', type=int, default=128,
                        help='Number of filters per filter size')
    parser.add_argument('--filter_sizes', type=int, nargs='+', default=[3, 5, 7],
                        help='Filter sizes for CNN')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Hidden layer dimension')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout probability')
    parser.add_argument('--pool_size', type=int, default=4,
                        help='Dynamic max pooling size (for CNN model)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=5.0,
                        help='Gradient clipping threshold')
    
    # Evaluation parameters
    parser.add_argument('--eval_k', type=int, nargs='+', default=[1, 3, 5],
                        help='K values for P@K and NDCG@K')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'mps', 'cpu'], help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # Checkpoint parameters
    parser.add_argument('--save_dir', type=str, default='models_bow',
                        help='Directory to save models')
    parser.add_argument('--save_freq', type=int, default=1,
                        help='Save model every N epochs')
    parser.add_argument('--early_stopping', type=int, default=5,
                        help='Early stopping patience (0 = disabled)')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str):
    """Get torch device"""
    if device_str == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    elif device_str == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    elif device_str == 'cuda' and torch.backends.mps.is_available():
        print("CUDA not available, using MPS instead")
        return torch.device('mps')
    else:
        return torch.device('cpu')


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, (features, labels) in enumerate(pbar):
        # Move to device
        features = features.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': total_loss / num_batches})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(model, dataloader, criterion, device, k_values=[1, 3, 5]):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        for features, labels in pbar:
            # Move to device
            features = features.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(features)
            loss = criterion(logits, labels)
            
            # Store predictions and labels
            # Convert logits to probabilities
            probs = torch.sigmoid(logits)
            all_predictions.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    
    # Concatenate all predictions and labels
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    # Compute metrics
    metrics = {}
    for k in k_values:
        p_at_k = precision_at_k(all_labels, all_predictions, k)
        ndcg_at_k_val = ndcg_at_k(all_labels, all_predictions, k)
        metrics[f'P@{k}'] = p_at_k
        metrics[f'NDCG@{k}'] = ndcg_at_k_val
    
    return avg_loss, metrics


def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    print("\n" + "="*60)
    print("Loading data...")
    print("="*60)
    
    train_features, train_labels, test_features, test_labels, num_features, num_labels = \
        load_bow_data(args.data_dir, args.train_file, args.test_file)
    
    # Print statistics
    print("\nData statistics:")
    train_stats = get_feature_statistics(train_features)
    print(f"  Train samples: {train_stats['num_samples']}")
    print(f"  Features: {train_stats['num_features']}")
    print(f"  Labels: {num_labels}")
    print(f"  Avg features per sample: {train_stats['avg_nnz_per_sample']:.2f}")
    print(f"  Sparsity: {train_stats['sparsity']:.4f}")
    
    # Limit features if specified
    if args.max_features and args.max_features < num_features:
        print(f"\nLimiting features to {args.max_features}")
        train_features = train_features[:, :args.max_features]
        test_features = test_features[:, :args.max_features]
        num_features = args.max_features
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, test_loader, dataset_info = create_bow_dataloaders(
        train_features, train_labels, test_features, test_labels,
        batch_size=args.batch_size, 
        use_sequence=False,  # Use dense BOW representation
        num_workers=args.num_workers
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Create model
    print("\n" + "="*60)
    print("Creating model...")
    print("="*60)
    
    model = get_model(
        model_type=args.model_type,
        vocab_size=num_features,
        num_labels=num_labels,
        embedding_dim=args.embedding_dim,
        num_filters=args.num_filters,
        filter_sizes=args.filter_sizes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        pool_size=args.pool_size
    )
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model type: {args.model_type}")
    print(f"  Total parameters: {num_params:,}")
    print(f"  Trainable parameters: {num_trainable:,}")
    
    # Loss function
    # BCE with logits loss (more numerically stable)
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    best_p5 = -1
    epochs_no_improve = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip
        )
        print(f"Train loss: {train_loss:.4f}")
        
        # Evaluate
        test_loss, test_metrics = evaluate(
            model, test_loader, criterion, device, args.eval_k
        )
        print(f"Test loss: {test_loss:.4f}")
        for metric_name, metric_value in test_metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
        
        # Update learning rate
        scheduler.step(test_metrics['P@5'])
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(
                args.save_dir, f'checkpoint_epoch_{epoch+1}.pt'
            )
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'test_loss': test_loss,
                'test_metrics': test_metrics,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
        
        # Save best model
        if test_metrics['P@5'] > best_p5:
            best_p5 = test_metrics['P@5']
            best_model_path = os.path.join(args.save_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'test_metrics': test_metrics,
                'args': vars(args),
            }, best_model_path)
            print(f"Saved best model (P@5={best_p5:.4f}) to {best_model_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        
        # Early stopping
        if args.early_stopping > 0 and epochs_no_improve >= args.early_stopping:
            print(f"\nEarly stopping triggered after {epochs_no_improve} epochs without improvement")
            break
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print(f"Best P@5: {best_p5:.4f}")
    print(f"Best model saved to: {os.path.join(args.save_dir, 'best_model.pt')}")


if __name__ == '__main__':
    main()

