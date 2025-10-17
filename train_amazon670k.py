#!/usr/bin/env python
"""
Training script for XML-CNN on Amazon-670K dataset

This is the EXACT dataset used in the paper (670,091 labels).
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
from data_loader_amazon import load_amazon_dataset, create_amazon_dataloaders, load_word2vec_embeddings
from metrics import precision_at_k, ndcg_at_k


def parse_args():
    parser = argparse.ArgumentParser(description='Train XML-CNN on Amazon-670K')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='data/Amazon-670K.raw',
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
    parser.add_argument('--word2vec_path', type=str, default=None,
                        help='Path to pre-trained Word2Vec file (.bin or .bin.gz). If not provided, uses random initialization.')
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
    parser.add_argument('--save_dir', type=str, default='models_amazon670k',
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


def train_epoch(model, dataloader, criterion, optimizer, device, grad_clip, epoch, global_step, log_interval=50, use_wandb=True):
    """Train for one epoch with batch-level logging"""
    model.train()
    total_loss = 0
    running_loss = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, (texts, labels) in enumerate(pbar):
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
        
        # Track losses
        batch_loss = loss.item()
        total_loss += batch_loss
        running_loss += batch_loss
        
        # Update progress bar
        pbar.set_postfix({'loss': batch_loss, 'avg_loss': total_loss / (batch_idx + 1)})
        
        # Log to W&B every N iterations
        if use_wandb and (batch_idx + 1) % log_interval == 0:
            avg_loss_interval = running_loss / log_interval
            wandb.log({
                'train/batch_loss': batch_loss,
                'train/avg_loss': total_loss / (batch_idx + 1),
                'train/running_avg_loss': avg_loss_interval,
                'train/global_step': global_step,
                'train/epoch': epoch,
                'train/batch': batch_idx + 1
            }, step=global_step)
            running_loss = 0
        
        global_step += 1
    
    return total_loss / len(dataloader), global_step


def evaluate(model, dataloader, criterion, device, k_values=[1, 3, 5]):
    """Evaluate model with GPU-accelerated metrics"""
    import time
    from metrics_gpu import compute_metrics_gpu_batch, aggregate_metrics
    
    print("\n" + "="*80)
    print("EVALUATION STARTED (GPU-accelerated)")
    print("="*80)
    
    model.eval()
    total_loss = 0
    total_samples = 0
    
    # Initialize metric accumulators
    metric_sums = {f'P@{k}': 0.0 for k in k_values}
    metric_sums.update({f'NDCG@{k}': 0.0 for k in k_values})
    
    print(f"Computing metrics on GPU batch-by-batch (no CPU transfer until final results)...")
    print(f"Processing {len(dataloader)} batches...")
    eval_start = time.time()
    
    with torch.no_grad():
        for batch_idx, (texts, labels) in enumerate(tqdm(dataloader, desc='Evaluating')):
            texts = texts.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(texts)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            # Compute metrics on GPU (no CPU transfer!)
            predictions = torch.sigmoid(outputs)
            batch_metrics = compute_metrics_gpu_batch(labels, predictions, k_values)
            
            # Accumulate sums
            batch_size = batch_metrics['batch_size']
            total_samples += batch_size
            for key in metric_sums.keys():
                metric_sums[key] += batch_metrics[key]
            
            # Progress update every 200 batches
            if (batch_idx + 1) % 200 == 0:
                elapsed = time.time() - eval_start
                batches_per_sec = (batch_idx + 1) / elapsed
                eta = (len(dataloader) - batch_idx - 1) / batches_per_sec
                print(f"  [{batch_idx + 1}/{len(dataloader)}] {batches_per_sec:.1f} batch/s, ETA: {eta:.0f}s")
    
    eval_time = time.time() - eval_start
    
    # Compute final averages
    avg_loss = total_loss / len(dataloader)
    metrics = aggregate_metrics(metric_sums, total_samples)
    
    print(f"\n✓ Evaluation completed in {eval_time:.1f}s")
    print(f"  Total samples processed: {total_samples:,}")
    print(f"  Speed: {total_samples/eval_time:.1f} samples/sec")
    print("="*80)
    print(f"EVALUATION COMPLETE")
    print("="*80 + "\n")
    
    return avg_loss, metrics


def main():
    args = parse_args()
    
    print("=" * 80)
    print("XML-CNN TRAINING ON AMAZON-670K")
    print("=" * 80)
    print("This is the EXACT dataset used in the paper (670,091 labels)")
    print("=" * 80)
    print()
    
    # Device setup
    if args.device == 'auto':
        # Automatically choose best available device
        if torch.cuda.is_available():
            args.device = 'cuda'
            num_gpus = torch.cuda.device_count()
            print(f"✓ Auto-selected: CUDA with {num_gpus} GPU(s)")
            for i in range(num_gpus):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        elif torch.backends.mps.is_available():
            args.device = 'mps'
            print("✓ Auto-selected: MPS (Apple Silicon GPU)")
        else:
            args.device = 'cpu'
            print("✓ Auto-selected: CPU")
    else:
        # Validate manually specified device
        if args.device == 'cuda' and not torch.cuda.is_available():
            print("⚠️  CUDA not available, falling back to MPS/CPU...")
            args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        elif args.device == 'cuda':
            num_gpus = torch.cuda.device_count()
            print(f"✓ Using CUDA with {num_gpus} GPU(s)")
            for i in range(num_gpus):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        
        if args.device == 'mps' and not torch.backends.mps.is_available():
            print("⚠️  MPS not available, falling back to CPU...")
            args.device = 'cpu'
    
    device = torch.device(args.device)
    use_multi_gpu = args.device == 'cuda' and torch.cuda.device_count() > 1
    print(f"Using device: {device}")
    if use_multi_gpu:
        print(f"Multi-GPU training enabled: {torch.cuda.device_count()} GPUs")
    print()
    
    # Initialize Weights & Biases
    if not args.no_wandb:
        # Update run name to include GPU info
        gpu_suffix = f"-{torch.cuda.device_count()}xH100" if args.device == 'cuda' else ""
        wandb_run_name = args.wandb_run_name or f"amazon670k-{args.filter_sizes}-{args.num_filters}f-{args.hidden_dim}h{gpu_suffix}"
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
    
    # Load pre-trained Word2Vec embeddings if provided
    pretrained_embeddings = None
    if args.word2vec_path:
        print("\n" + "=" * 80)
        print("LOADING PRE-TRAINED WORD2VEC EMBEDDINGS (as per paper)")
        print("=" * 80)
        pretrained_embeddings = load_word2vec_embeddings(
            vocab, 
            args.word2vec_path, 
            args.embedding_dim
        )
        print(f"✓ Embedding matrix shape: {pretrained_embeddings.shape}")
    else:
        print("\n⚠️  WARNING: No Word2Vec embeddings provided - using random initialization")
        print("   Paper uses pre-trained Word2Vec (GoogleNews-vectors-negative300)")
        print("   Download from: https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit")
    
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
    # Enable pin_memory for CUDA for faster data transfer
    pin_memory = (args.device == 'cuda')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory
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
        dropout=args.dropout,
        pretrained_embeddings=pretrained_embeddings
    )
    
    # Enable multi-GPU training if available
    if use_multi_gpu:
        print(f"Wrapping model with DataParallel for {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
    
    model = model.to(device)
    
    # Count parameters
    # For DataParallel, access the module directly
    param_model = model.module if use_multi_gpu else model
    total_params = sum(p.numel() for p in param_model.parameters())
    trainable_params = sum(p.numel() for p in param_model.parameters() if p.requires_grad)
    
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
    if use_multi_gpu:
        print(f"  Multi-GPU: DataParallel across {torch.cuda.device_count()} GPUs")
        print(f"  Effective batch size: {args.batch_size * torch.cuda.device_count()}")
    
    # Log model info to wandb
    if not args.no_wandb:
        wandb.config.update({
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / 1024 / 1024,
            'vocab_size': len(vocab),
            'num_labels': num_labels,
            'num_gpus': torch.cuda.device_count() if use_multi_gpu else 1,
            'effective_batch_size': args.batch_size * (torch.cuda.device_count() if use_multi_gpu else 1),
            'log_interval': 50  # Log every 50 batches
        })
        
        # Define custom charts for better visualization
        wandb.define_metric("train/global_step")
        wandb.define_metric("train/*", step_metric="train/global_step")
        wandb.define_metric("val/*", step_metric="global_step")
        wandb.define_metric("epoch")
        wandb.define_metric("learning_rate", step_metric="global_step")
    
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
    global_step = 0  # Track global step across all epochs
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print("-" * 40)
        
        # Train with batch-level logging
        train_loss, global_step = train_epoch(
            model, train_loader, criterion, optimizer, device, args.grad_clip,
            epoch=epoch + 1, global_step=global_step, log_interval=50,
            use_wandb=(not args.no_wandb)
        )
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
        
        # Log epoch-level metrics to wandb
        if not args.no_wandb:
            wandb_log = {
                'epoch': epoch + 1,
                'train/epoch_loss': train_loss,
                'val/loss': val_loss,
                'learning_rate': current_lr,
                'global_step': global_step,
            }
            # Add all validation metrics
            for metric_name, metric_value in val_metrics.items():
                wandb_log[f'val/{metric_name}'] = metric_value
            
            wandb.log(wandb_log, step=global_step)
        
        # Save best model
        if val_metrics['P@1'] > best_metric:
            best_metric = val_metrics['P@1']
            patience_counter = 0
            
            save_path = os.path.join(args.save_dir, 'best_model.pt')
            # Save the unwrapped model for DataParallel
            model_to_save = model.module if use_multi_gpu else model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'args': vars(args),
                'num_gpus': torch.cuda.device_count() if use_multi_gpu else 1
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

