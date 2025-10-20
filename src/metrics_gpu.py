"""
GPU-accelerated evaluation metrics for extreme multi-label classification
All computation stays on GPU, only final results transferred to CPU
"""

import torch
import numpy as np


def precision_at_k_gpu(y_true, y_pred_scores, k=5):
    """
    Compute Precision@K on GPU
    
    Args:
        y_true: True labels (batch_size, n_labels) - torch.Tensor on GPU
        y_pred_scores: Predicted scores (batch_size, n_labels) - torch.Tensor on GPU
        k: Number of top predictions to consider
    
    Returns:
        Average precision@k (scalar, on CPU)
    """
    # Get top-k indices (returns indices in ascending order, so we flip)
    _, top_k_indices = torch.topk(y_pred_scores, k, dim=1, largest=True)
    
    # Gather true labels at top-k positions
    top_k_labels = torch.gather(y_true, 1, top_k_indices)
    
    # Precision@k = (number of correct predictions in top-k) / k
    # Ensure float division
    precision = top_k_labels.float().sum(dim=1) / float(k)
    
    # Return mean as CPU scalar
    return precision.mean().item()


def ndcg_at_k_gpu(y_true, y_pred_scores, k=5):
    """
    Compute NDCG@K on GPU
    
    Args:
        y_true: True labels (batch_size, n_labels) - torch.Tensor on GPU
        y_pred_scores: Predicted scores (batch_size, n_labels) - torch.Tensor on GPU
        k: Number of top predictions to consider
    
    Returns:
        Average NDCG@k (scalar, on CPU)
    """
    batch_size = y_true.shape[0]
    device = y_true.device
    
    # Get top-k indices
    _, top_k_indices = torch.topk(y_pred_scores, k, dim=1, largest=True)
    
    # Gather true labels at top-k positions
    top_k_labels = torch.gather(y_true, 1, top_k_indices)
    
    # Compute discount factors: 1/log2(rank+1) for ranks 1 to k
    # ranks are 1-indexed: [1, 2, 3, ..., k]
    ranks = torch.arange(1, k + 1, dtype=torch.float32, device=device)
    discount = 1.0 / torch.log2(ranks + 1)  # Shape: (k,)
    
    # Compute DCG@k: sum of (relevance * discount)
    dcg = (top_k_labels * discount).sum(dim=1)  # Shape: (batch_size,)
    
    # Compute ideal DCG@k (iDCG)
    # Number of relevant items per sample
    n_relevant = y_true.sum(dim=1)  # Shape: (batch_size,)
    
    # iDCG = sum of discounts for first min(k, n_relevant) positions
    # For each sample, we need sum of discount[:min(k, n_relevant[i])]
    idcg = torch.zeros(batch_size, device=device)
    for i in range(batch_size):
        n_rel = int(n_relevant[i].item())
        if n_rel > 0:
            idcg[i] = discount[:min(k, n_rel)].sum()
    
    # NDCG@k = DCG / iDCG (avoid division by zero)
    ndcg = torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg))
    
    # Return mean as CPU scalar
    return ndcg.mean().item()


def ndcg_at_k_gpu_vectorized(y_true, y_pred_scores, k=5):
    """
    Fully vectorized NDCG@K on GPU (faster version)
    
    Args:
        y_true: True labels (batch_size, n_labels) - torch.Tensor on GPU
        y_pred_scores: Predicted scores (batch_size, n_labels) - torch.Tensor on GPU
        k: Number of top predictions to consider
    
    Returns:
        Average NDCG@k (scalar, on CPU)
    """
    device = y_true.device
    batch_size = y_true.shape[0]
    
    # Get top-k indices
    _, top_k_indices = torch.topk(y_pred_scores, k, dim=1, largest=True)
    
    # Gather true labels at top-k positions
    top_k_labels = torch.gather(y_true, 1, top_k_indices)
    
    # Compute discount factors
    ranks = torch.arange(1, k + 1, dtype=torch.float32, device=device)
    discount = 1.0 / torch.log2(ranks + 1)
    
    # Compute DCG@k
    dcg = (top_k_labels * discount).sum(dim=1)
    
    # Compute iDCG vectorized
    n_relevant = y_true.sum(dim=1).long()  # (batch_size,)
    n_relevant_clamped = torch.clamp(n_relevant, max=k)
    
    # Create mask for iDCG computation
    # For each sample, mask out positions beyond n_relevant
    mask = torch.arange(k, device=device).unsqueeze(0) < n_relevant_clamped.unsqueeze(1)
    idcg = (discount * mask).sum(dim=1)
    
    # NDCG@k = DCG / iDCG
    ndcg = torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg))
    
    return ndcg.mean().item()


def compute_metrics_gpu_batch(y_true, y_pred_scores, k_values=[1, 3, 5]):
    """
    Compute all metrics for a batch on GPU
    
    Args:
        y_true: True labels (batch_size, n_labels) - torch.Tensor on GPU
        y_pred_scores: Predicted scores (batch_size, n_labels) - torch.Tensor on GPU
        k_values: List of k values
    
    Returns:
        Dictionary with batch_size and sum of metrics (to be averaged later)
    """
    device = y_true.device
    batch_size = y_true.shape[0]
    max_k = max(k_values)
    
    # Get top-k indices ONCE for all k values (more efficient)
    _, top_k_indices = torch.topk(y_pred_scores, max_k, dim=1, largest=True)
    top_k_labels = torch.gather(y_true, 1, top_k_indices)
    
    # Precompute discount factors for NDCG
    ranks = torch.arange(1, max_k + 1, dtype=torch.float32, device=device)
    dcg_discounts = 1.0 / torch.log2(ranks + 1)
    
    results = {'batch_size': batch_size}
    
    for k in k_values:
        # Precision@k: sum across all samples (not average!)
        p_at_k_sum = (top_k_labels[:, :k].sum(dim=1) / float(k)).sum().item()
        results[f'P@{k}'] = p_at_k_sum
        
        # NDCG@k
        # DCG for all samples
        dcg = (top_k_labels[:, :k] * dcg_discounts[:k]).sum(dim=1)
        
        # iDCG for all samples (vectorized)
        n_relevant = y_true.sum(dim=1).long()
        n_relevant_clamped = torch.clamp(n_relevant, max=k)
        mask = torch.arange(k, device=device).unsqueeze(0) < n_relevant_clamped.unsqueeze(1)
        idcg = (dcg_discounts[:k] * mask).sum(dim=1)
        
        # NDCG = DCG / iDCG, sum across samples
        ndcg = torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg))
        ndcg_at_k_sum = ndcg.sum().item()
        results[f'NDCG@{k}'] = ndcg_at_k_sum
    
    return results


def aggregate_metrics(metric_sums, total_samples):
    """
    Aggregate metrics from batches
    
    Args:
        metric_sums: Dictionary of summed metrics
        total_samples: Total number of samples
    
    Returns:
        Dictionary of averaged metrics
    """
    results = {}
    for key, value in metric_sums.items():
        if key != 'batch_size':
            results[key] = value / total_samples
    return results

