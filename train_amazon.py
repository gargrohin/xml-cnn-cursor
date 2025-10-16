#!/usr/bin/env python
"""
Training script for XML-CNN on AmazonCat-13K dataset
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
from tqdm import tqdm
import wandb

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import XMLCNN
from data_loader_amazon import load_amazon_dataset, create_amazon_dataloaders
from metrics import precision_at_k, ndcg_at_k


def parse_args():
    parser = argparse.ArgumentParser(description='Train XML-CNN on AmazonCat-13K')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='data/AmazonCat-13K.raw',
                        help='Path to dataset directory')
    parser.add_argument('--max_vocab_size', type=int, default=50000,
                        help='Maximum vocabulary size')
    parser.add_argument('--min_freq', type=int, default=2,
                        help='Minimum word frequency')
    parser.add_argument('--max_length', type=int, default=500,
                        help='Maximum sequence length')
    
    # Model
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension')
    parser.add_argument('--filter_sizes', type=int, nargs='+', default=[2, 3, 4, 5],
                        help='CNN filter sizes (paper uses [2,3,4,5])')
    parser.add_argument('--num_filters', type=int, default=128,
                        help='Number of filters per size')
    parser.add_argument('--num_pooling_chunks', type=int, default=3,
                        help='Number of chunks for dynamic max pooling')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Hidden layer dimension')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=5.0,
                        help='Gradient clipping')
    parser.add_argument('--early_stopping_patience', type=int, default=3,
                        help='Early stopping patience')
    
    # System
    parser.add_argument('--device', type=str, default='auto',
                        choices=['cuda', 'mps', 'cpu', 'auto'],
                        help='Device to use (auto will choose best available)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='models_amazon',
                        help='Directory to save models')
    
    # Testing
    parser.add_argument('--test_mode', action='store_true',
                        help='Run in test mode with small subset')
    parser.add_argument('--test_samples', type=int, default=1000,
                        help='Number of samples for test mode')
    
    # Logging
    parser.add_argument('--wandb_project', type=str, default='xml-cnn-reproduction',
                        help='Weights & Biases project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='Weights & Biases run name')
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable Weights & Biases logging')
    
    return parser.parse_args()


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for texts, labels in pbar:
        texts = texts.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device, k_values=[1, 3, 5]):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for texts, labels in tqdm(dataloader, desc='Evaluating'):
            texts = texts.to(device)
            labels = labels.to(device)
            
            outputs = model(texts)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            # Store predictions and labels
            all_predictions.append(torch.sigmoid(outputs).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    # Concatenate all batches
    all_predictions = np.vstack(all_predictions)
    all_labels = np.vstack(all_labels)
    
    # Compute metrics
    avg_loss = total_loss / len(dataloader)
    metrics = {}
    
    for k in k_values:
        p_at_k = precision_at_k(all_labels, all_predictions, k)
        n_at_k = ndcg_at_k(all_labels, all_predictions, k)
        metrics[f'P@{k}'] = p_at_k
        metrics[f'NDCG@{k}'] = n_at_k
    
    return avg_loss, metrics


def main():
    args = parse_args()
    
    print("=" * 80)
    print("XML-CNN TRAINING ON AMAZONCAT-13K")
    print("=" * 80)
    print()
    
    # Device setup
    if args.device == 'auto':
        # Automatically choose best available device
        if torch.backends.mps.is_available():
            args.device = 'mps'
            print("✓ Auto-selected: MPS (Apple Silicon GPU)")
        elif torch.cuda.is_available():
            args.device = 'cuda'
            print("✓ Auto-selected: CUDA GPU")
        else:
            args.device = 'cpu'
            print("✓ Auto-selected: CPU")
    else:
        # Validate manually specified device
        if args.device == 'cuda' and not torch.cuda.is_available():
            print("⚠️  CUDA not available, falling back to MPS/CPU...")
            args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        
        if args.device == 'mps' and not torch.backends.mps.is_available():
            print("⚠️  MPS not available, falling back to CPU...")
            args.device = 'cpu'
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print()
    
    # Initialize Weights & Biases
    if not args.no_wandb:
        wandb_run_name = args.wandb_run_name or f"amazon-{args.filter_sizes}-{args.num_filters}f-{args.hidden_dim}h"
        wandb.init(
            project=args.wandb_project,
            name=wandb_run_name,
            config=vars(args)
        )
        print("✓ Weights & Biases initialized")
        print(f"  Project: {args.wandb_project}")
        print(f"  Run: {wandb_run_name}")
        print()
    
    # Load data
    print("-" * 80)
    print("LOADING DATA")
    print("-" * 80)
    
    train_dataset, test_dataset, vocab, num_labels = load_amazon_dataset(
        args.data_dir,
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq,
        max_length=args.max_length
    )
    
    # Test mode: use subset
    if args.test_mode:
        print()
        print("⚠️  TEST MODE: Using small subset of data")
        train_indices = np.random.choice(len(train_dataset), args.test_samples, replace=False)
        test_indices = np.random.choice(len(test_dataset), args.test_samples // 5, replace=False)
        
        train_dataset = Subset(train_dataset, train_indices)
        test_dataset = Subset(test_dataset, test_indices)
        
        print(f"  Train samples: {len(train_dataset):,}")
        print(f"  Test samples: {len(test_dataset):,}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False  # MPS doesn't support pin_memory yet
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    print()
    print("-" * 80)
    print("MODEL SETUP")
    print("-" * 80)
    
    # Create model
    model = XMLCNN(
        vocab_size=len(vocab),
        num_labels=num_labels,
        embedding_dim=args.embedding_dim,
        filter_sizes=args.filter_sizes,
        num_filters=args.num_filters,
        num_pooling_chunks=args.num_pooling_chunks,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: XML-CNN")
    print(f"  Vocabulary size: {len(vocab):,}")
    print(f"  Number of labels: {num_labels:,}")
    print(f"  Embedding dim: {args.embedding_dim}")
    print(f"  Filter sizes: {args.filter_sizes}")
    print(f"  Num filters: {args.num_filters}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")
    
    # Log model info to wandb
    if not args.no_wandb:
        wandb.config.update({
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / 1024 / 1024,
            'vocab_size': len(vocab),
            'num_labels': num_labels
        })
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    print()
    print("-" * 80)
    print("TRAINING")
    print("-" * 80)
    print()
    
    best_metric = 0
    patience_counter = 0
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print("-" * 40)
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.grad_clip)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Evaluate
        val_loss, val_metrics = evaluate(model, test_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}")
        
        for metric_name, metric_value in val_metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics['P@1'])
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.6f}")
        
        # Log to wandb
        if not args.no_wandb:
            wandb_log = {
                'epoch': epoch + 1,
                'train/loss': train_loss,
                'val/loss': val_loss,
                'learning_rate': current_lr,
            }
            # Add all validation metrics
            for metric_name, metric_value in val_metrics.items():
                wandb_log[f'val/{metric_name}'] = metric_value
            
            wandb.log(wandb_log)
        
        # Save best model
        if val_metrics['P@1'] > best_metric:
            best_metric = val_metrics['P@1']
            patience_counter = 0
            
            save_path = os.path.join(args.save_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'args': vars(args)
            }, save_path)
            print(f"✓ Saved best model (P@1: {best_metric:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{args.early_stopping_patience})")
        
        # Early stopping
        if patience_counter >= args.early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch + 1} epochs")
            break
        
        print()
    
    print("=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best P@1: {best_metric:.4f}")
    print(f"Model saved to: {args.save_dir}/best_model.pt")
    
    # Log final summary to wandb
    if not args.no_wandb:
        wandb.run.summary['best_p@1'] = best_metric
        wandb.run.summary['total_epochs'] = epoch + 1
        wandb.finish()
        print("✓ Weights & Biases run completed")


if __name__ == '__main__':
    main()

