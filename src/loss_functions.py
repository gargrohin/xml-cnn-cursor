"""
Loss functions for XML-CNN - EXACT implementation from paper
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class XMLCNNLoss(nn.Module):
    """
    EXACT Binary Cross-Entropy loss from XML-CNN paper (Section 3.2, Equation 2):
    
    Loss = -1/n ∑(i=1 to n) ∑(j=1 to L) [y_ij log(σ(f_ij)) + (1-y_ij)log(1-σ(f_ij))]
    
    where:
    - n = batch size
    - L = number of labels  
    - σ = sigmoid function
    - y_ij ∈ {0, 1} = true label
    - f_ij = raw model output (logit)
    
    KEY DIFFERENCE from PyTorch default:
    - Paper: averages over BATCH (n) only, sums over LABELS (L)
    - PyTorch BCEWithLogitsLoss(reduction='mean'): averages over BOTH n and L
    
    This is CRITICAL for sparse labels:
    - Amazon-670K: 670,091 labels, ~5 positive per sample
    - PyTorch default dilutes gradients 670,091x!
    - Paper's approach: gradients scale with actual signal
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
        # Compute BCE per element (no reduction yet)
        # This computes: y*log(σ(f)) + (1-y)*log(1-σ(f)) for each element
        bce_per_element = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        
        # Paper's reduction: sum over labels (dim=1), average over batch (dim=0)
        # This gives us -1/n ∑(i) ∑(j) BCE_ij
        loss = bce_per_element.sum(dim=1).mean(dim=0)
        
        return loss


class StandardBCELoss(nn.Module):
    """
    Standard PyTorch BCE for comparison.
    
    This averages over BOTH batch and labels:
    Loss = -1/(n*L) ∑∑ BCE_ij
    
    For 670K labels, this is 670K times smaller than paper's loss!
    """
    
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
    
    def forward(self, logits, targets):
        return self.bce(logits, targets)
