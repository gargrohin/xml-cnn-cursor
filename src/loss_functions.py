"""
Custom loss functions for XML-CNN matching the paper's specifications
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PaperXMLLoss(nn.Module):
    """
    Loss function matching the paper's specification:
    
    Loss = -1/n ∑(i=1 to n) ∑(j ∈ y_i^+) 1/|y_i^+| log(p̂_ij)
    
    This ONLY considers positive labels, normalized by the number of 
    positive labels per sample, then averaged over samples.
    
    This is different from standard BCE which includes negative labels!
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (batch_size, num_labels) - raw model outputs
            targets: (batch_size, num_labels) - binary labels (0 or 1)
        
        Returns:
            loss: scalar tensor
        """
        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(logits)
        
        # Compute log probabilities (with numerical stability)
        log_probs = F.logsigmoid(logits)  # log(sigmoid(x)) = logsigmoid(x)
        
        # Only consider positive labels: multiply by targets (zeros out negatives)
        weighted_log_probs = targets * log_probs
        
        # Sum over labels for each sample
        sum_per_sample = weighted_log_probs.sum(dim=1)
        
        # Count positive labels per sample
        num_positive_per_sample = targets.sum(dim=1).clamp(min=1)  # Avoid division by zero
        
        # Normalize by number of positive labels per sample
        normalized_per_sample = sum_per_sample / num_positive_per_sample
        
        # Average over batch and negate (for minimization)
        loss = -normalized_per_sample.mean()
        
        return loss


class AdaptiveBCELoss(nn.Module):
    """
    Standard BCE but with adaptive scaling for sparse labels.
    
    This uses full BCE (positive and negative) but adjusts the reduction
    to avoid gradient scaling issues with very large label spaces.
    """
    
    def __init__(self, reduction='batch_mean'):
        super().__init__()
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (batch_size, num_labels)
            targets: (batch_size, num_labels)
        
        Returns:
            loss: scalar tensor
        """
        # Compute element-wise BCE
        loss_matrix = self.bce(logits, targets)
        
        if self.reduction == 'batch_mean':
            # Average over batch only (not over labels)
            # This prevents gradient scaling issues with large label spaces
            loss = loss_matrix.sum(dim=1).mean()
        elif self.reduction == 'sample_mean':
            # Average over both dimensions
            loss = loss_matrix.mean()
        elif self.reduction == 'sum':
            # Sum over everything
            loss = loss_matrix.sum()
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}")
        
        return loss

