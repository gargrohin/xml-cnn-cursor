"""
Training script for XML-CNN
"""

import argparse
import torch
import os
import json
from src.model import XMLCNN
from src.data_utils import load_dataset, create_data_loaders
from src.trainer import Trainer
from src.metrics import evaluate_model, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Train XML-CNN model')
    
    # Data arguments
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (e.g., RCV1, EUR-Lex, Amazon-670K)')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Root directory for datasets')
    parser.add_argument('--max_length', type=int, default=500,
                        help='Maximum sequence length')
    
    # Model arguments
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Dimension of word embeddings')
    parser.add_argument('--filter_sizes', type=int, nargs='+', default=[2, 3, 4, 5],
                        help='Convolutional filter sizes')
    parser.add_argument('--num_filters', type=int, default=128,
                        help='Number of filters per filter size')
    parser.add_argument('--num_pooling_chunks', type=int, default=3,
                        help='Number of chunks for dynamic max pooling')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Dimension of hidden bottleneck layer')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout probability')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay for regularization')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help='Early stopping patience')
    
    # Other arguments
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save model checkpoints')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda, mps, or cpu)')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)
    import random
    random.seed(seed)


def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Set device (support CUDA, MPS, and CPU)
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    elif args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
    elif args.device == 'cuda' and torch.backends.mps.is_available():
        # If CUDA requested but not available, try MPS
        device = torch.device('mps')
        print("CUDA not available, using MPS instead")
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    dataset_save_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(dataset_save_dir, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    config_path = os.path.join(dataset_save_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to {config_path}")
    
    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    train_dataset, test_dataset, vocab, num_labels = load_dataset(
        args.data_dir,
        args.dataset,
        max_length=args.max_length
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of labels: {num_labels}")
    
    # Split training data into train and validation
    train_size = int(0.75 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset,
        [train_size, val_size]
    )
    
    print(f"Training samples (after split): {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader, _ = create_data_loaders(
        train_dataset,
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    val_loader, test_loader = create_data_loaders(
        val_dataset,
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("\nCreating model...")
    model = XMLCNN(
        vocab_size=len(vocab),
        num_labels=num_labels,
        embedding_dim=args.embedding_dim,
        filter_sizes=args.filter_sizes,
        num_filters=args.num_filters,
        num_pooling_chunks=args.num_pooling_chunks,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        save_dir=dataset_save_dir
    )
    
    # Train model
    history = trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience
    )
    
    # Save training history
    trainer.save_history()
    
    # Load best model and evaluate on test set
    print("\n" + "="*60)
    print("Evaluating best model on test set...")
    print("="*60)
    
    trainer.load_checkpoint('best_model.pt')
    test_metrics = evaluate_model(model, test_loader, device)
    print_metrics(test_metrics, dataset_name=f"{args.dataset} (Test Set)")
    
    # Save test results
    test_results_path = os.path.join(dataset_save_dir, 'test_results.json')
    with open(test_results_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Test results saved to {test_results_path}")


if __name__ == '__main__':
    main()
