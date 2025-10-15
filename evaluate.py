"""
Evaluation script for XML-CNN
"""

import argparse
import torch
import json
from src.model import XMLCNN
from src.data_utils import load_dataset, create_data_loaders
from src.metrics import evaluate_model, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate XML-CNN model')
    
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Root directory for datasets')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda, mps, or cpu)')
    parser.add_argument('--k_values', type=int, nargs='+', default=[1, 3, 5],
                        help='K values for P@K and NDCG@K')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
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
    
    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    _, test_dataset, vocab, num_labels = load_dataset(
        args.data_dir,
        args.dataset
    )
    
    print(f"Test samples: {len(test_dataset)}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of labels: {num_labels}")
    
    # Create data loader
    _, test_loader = create_data_loaders(
        test_dataset,
        test_dataset,
        batch_size=args.batch_size
    )
    
    # Load model configuration
    import os
    model_dir = os.path.dirname(args.model_path)
    config_path = os.path.join(model_dir, 'config.json')
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print("\nLoaded model configuration:")
        for key, value in config.items():
            if key in ['embedding_dim', 'filter_sizes', 'num_filters', 
                      'num_pooling_chunks', 'hidden_dim', 'dropout']:
                print(f"  {key}: {value}")
    else:
        # Use default configuration
        config = {
            'embedding_dim': 300,
            'filter_sizes': [2, 3, 4, 5],
            'num_filters': 128,
            'num_pooling_chunks': 3,
            'hidden_dim': 512,
            'dropout': 0.5
        }
        print("\nUsing default model configuration")
    
    # Create model
    print("\nCreating model...")
    model = XMLCNN(
        vocab_size=len(vocab),
        num_labels=num_labels,
        embedding_dim=config['embedding_dim'],
        filter_sizes=config['filter_sizes'],
        num_filters=config['num_filters'],
        num_pooling_chunks=config['num_pooling_chunks'],
        hidden_dim=config['hidden_dim'],
        dropout=config['dropout']
    )
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    if 'epoch' in checkpoint:
        print(f"Model trained for {checkpoint['epoch'] + 1} epochs")
    
    # Evaluate
    print("\n" + "="*60)
    print("Evaluating model on test set...")
    print("="*60)
    
    metrics = evaluate_model(model, test_loader, device, k_values=args.k_values)
    print_metrics(metrics, dataset_name=args.dataset)
    
    # Save results
    results_path = args.model_path.replace('.pt', '_eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == '__main__':
    main()
