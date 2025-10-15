"""
Evaluation metrics for extreme multi-label classification
"""

import numpy as np
import torch
from sklearn.metrics import f1_score


def precision_at_k(y_true, y_pred_scores, k=5):
    """
    Compute Precision@K
    
    Args:
        y_true: True labels (n_samples, n_labels) - binary or sparse
        y_pred_scores: Predicted scores (n_samples, n_labels)
        k: Number of top predictions to consider
    
    Returns:
        Average precision@k across all samples
    """
    n_samples = y_true.shape[0]
    precisions = []
    
    for i in range(n_samples):
        # Get true labels for this sample
        if hasattr(y_true, 'toarray'):
            true_labels = y_true[i].toarray().flatten()
        else:
            true_labels = y_true[i]
        
        # Get top-k predictions
        top_k_indices = np.argsort(y_pred_scores[i])[-k:][::-1]
        
        # Count how many of top-k predictions are correct
        n_correct = sum(true_labels[idx] for idx in top_k_indices)
        
        # Precision@k for this sample
        precisions.append(n_correct / k)
    
    return np.mean(precisions)


def ndcg_at_k(y_true, y_pred_scores, k=5):
    """
    Compute Normalized Discounted Cumulative Gain @ K
    
    Args:
        y_true: True labels (n_samples, n_labels) - binary or sparse
        y_pred_scores: Predicted scores (n_samples, n_labels)
        k: Number of top predictions to consider
    
    Returns:
        Average NDCG@k across all samples
    """
    n_samples = y_true.shape[0]
    ndcgs = []
    
    for i in range(n_samples):
        # Get true labels for this sample
        if hasattr(y_true, 'toarray'):
            true_labels = y_true[i].toarray().flatten()
        else:
            true_labels = y_true[i]
        
        # Get top-k predictions
        top_k_indices = np.argsort(y_pred_scores[i])[-k:][::-1]
        
        # Compute DCG@k
        dcg = 0.0
        for rank, idx in enumerate(top_k_indices, start=1):
            if true_labels[idx] > 0:
                dcg += 1.0 / np.log2(rank + 1)
        
        # Compute ideal DCG@k
        n_relevant = int(true_labels.sum())
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(k, n_relevant) + 1))
        
        # Compute NDCG@k
        if idcg > 0:
            ndcgs.append(dcg / idcg)
        else:
            ndcgs.append(0.0)
    
    return np.mean(ndcgs)


def evaluate_model(model, data_loader, device, k_values=[1, 3, 5]):
    """
    Evaluate model on a dataset
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation data
        device: Device to run evaluation on
        k_values: List of k values for P@K and NDCG@K
    
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_labels = []
    all_scores = []
    
    with torch.no_grad():
        for texts, labels in data_loader:
            texts = texts.to(device)
            
            # Get predictions
            logits = model(texts)
            scores = torch.sigmoid(logits)
            
            all_labels.append(labels.cpu().numpy())
            all_scores.append(scores.cpu().numpy())
    
    # Concatenate all batches
    y_true = np.vstack(all_labels)
    y_scores = np.vstack(all_scores)
    
    # Compute metrics
    results = {}
    
    for k in k_values:
        results[f'P@{k}'] = precision_at_k(y_true, y_scores, k=k)
        results[f'NDCG@{k}'] = ndcg_at_k(y_true, y_scores, k=k)
    
    return results


def print_metrics(results, dataset_name=''):
    """
    Print evaluation metrics in a formatted way
    
    Args:
        results: Dictionary of evaluation metrics
        dataset_name: Name of dataset (for display)
    """
    if dataset_name:
        print(f"\n{'='*50}")
        print(f"Results on {dataset_name}")
        print(f"{'='*50}")
    
    # Extract k values
    k_values = sorted(set(int(key.split('@')[1]) for key in results.keys() if '@' in key))
    
    # Print P@K
    print("\nPrecision@K:")
    for k in k_values:
        if f'P@{k}' in results:
            print(f"  P@{k}: {results[f'P@{k}']:.4f}")
    
    # Print NDCG@K
    print("\nNDCG@K:")
    for k in k_values:
        if f'NDCG@{k}' in results:
            print(f"  NDCG@{k}: {results[f'NDCG@{k}']:.4f}")
    
    print(f"{'='*50}\n")


def compute_metrics_batch(y_true, y_pred_scores, k_values=[1, 3, 5]):
    """
    Compute all metrics for a batch
    
    Args:
        y_true: True labels
        y_pred_scores: Predicted scores
        k_values: List of k values
    
    Returns:
        Dictionary of metrics
    """
    results = {}
    
    for k in k_values:
        results[f'P@{k}'] = precision_at_k(y_true, y_pred_scores, k=k)
        results[f'NDCG@{k}'] = ndcg_at_k(y_true, y_pred_scores, k=k)
    
    return results


