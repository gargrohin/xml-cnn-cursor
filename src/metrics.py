"""
Evaluation metrics for extreme multi-label classification
Optimized version with efficient batch computation
"""

import numpy as np
import torch
from sklearn.metrics import f1_score


def precision_at_k(y_true, y_pred_scores, k=5):
    """
    Compute Precision@K (optimized version)
    
    Args:
        y_true: True labels (n_samples, n_labels) - binary or sparse
        y_pred_scores: Predicted scores (n_samples, n_labels)
        k: Number of top predictions to consider
    
    Returns:
        Average precision@k across all samples
    """
    n_samples = y_true.shape[0]
    
    # Get top-k indices for all samples at once (vectorized)
    # argsort returns indices in ascending order, so we take last k and reverse
    top_k_indices = np.argsort(y_pred_scores, axis=1)[:, -k:][:, ::-1]
    
    # For each sample, count correct predictions in top-k
    precisions = np.zeros(n_samples)
    for i in range(n_samples):
        true_labels = y_true[i] if not hasattr(y_true, 'toarray') else y_true[i].toarray().flatten()
        n_correct = np.sum(true_labels[top_k_indices[i]])
        precisions[i] = n_correct / k
    
    return np.mean(precisions)


def ndcg_at_k(y_true, y_pred_scores, k=5):
    """
    Compute Normalized Discounted Cumulative Gain @ K (optimized version)
    
    Args:
        y_true: True labels (n_samples, n_labels) - binary or sparse
        y_pred_scores: Predicted scores (n_samples, n_labels)
        k: Number of top predictions to consider
    
    Returns:
        Average NDCG@k across all samples
    """
    n_samples = y_true.shape[0]
    
    # Get top-k indices for all samples at once (vectorized)
    top_k_indices = np.argsort(y_pred_scores, axis=1)[:, -k:][:, ::-1]
    
    # Precompute discount factors for DCG
    discount = 1.0 / np.log2(np.arange(2, k + 2))  # ranks 1 to k
    
    ndcgs = np.zeros(n_samples)
    for i in range(n_samples):
        true_labels = y_true[i] if not hasattr(y_true, 'toarray') else y_true[i].toarray().flatten()
        
        # Compute DCG@k
        relevance = true_labels[top_k_indices[i]]
        dcg = np.sum(relevance * discount)
        
        # Compute ideal DCG@k
        n_relevant = int(true_labels.sum())
        if n_relevant > 0:
            idcg = np.sum(discount[:min(k, n_relevant)])
            ndcgs[i] = dcg / idcg
        else:
            ndcgs[i] = 0.0
    
    return np.mean(ndcgs)


def compute_metrics_efficient(y_true, y_pred_scores, k_values=[1, 3, 5]):
    """
    Compute P@k and NDCG@k for multiple k values efficiently
    Does ONE argsort per sample instead of 2*len(k_values)
    
    Args:
        y_true: True labels (n_samples, n_labels)
        y_pred_scores: Predicted scores (n_samples, n_labels)
        k_values: List of k values to compute
    
    Returns:
        Dictionary of metrics {P@k: value, NDCG@k: value}
    """
    n_samples = y_true.shape[0]
    max_k = max(k_values)
    
    # Get top-max_k indices for all samples ONCE
    top_k_indices = np.argsort(y_pred_scores, axis=1)[:, -max_k:][:, ::-1]
    
    # Precompute discount factors
    discount = 1.0 / np.log2(np.arange(2, max_k + 2))
    
    # Initialize results
    results = {}
    p_at_k_results = {k: [] for k in k_values}
    ndcg_at_k_results = {k: [] for k in k_values}
    
    # Compute all metrics in one pass
    for i in range(n_samples):
        true_labels = y_true[i] if not hasattr(y_true, 'toarray') else y_true[i].toarray().flatten()
        
        # Compute for all k values using the same top_k_indices
        for k in k_values:
            # Precision@k
            n_correct = np.sum(true_labels[top_k_indices[i, :k]])
            p_at_k_results[k].append(n_correct / k)
            
            # NDCG@k
            relevance = true_labels[top_k_indices[i, :k]]
            dcg = np.sum(relevance * discount[:k])
            
            n_relevant = int(true_labels.sum())
            if n_relevant > 0:
                idcg = np.sum(discount[:min(k, n_relevant)])
                ndcg_at_k_results[k].append(dcg / idcg)
            else:
                ndcg_at_k_results[k].append(0.0)
    
    # Average results
    for k in k_values:
        results[f'P@{k}'] = np.mean(p_at_k_results[k])
        results[f'NDCG@{k}'] = np.mean(ndcg_at_k_results[k])
    
    return results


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
    
    # Compute metrics efficiently
    results = compute_metrics_efficient(y_true, y_scores, k_values)
    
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
    Compute all metrics for a batch (uses efficient implementation)
    
    Args:
        y_true: True labels
        y_pred_scores: Predicted scores
        k_values: List of k values
    
    Returns:
        Dictionary of metrics
    """
    return compute_metrics_efficient(y_true, y_pred_scores, k_values)
