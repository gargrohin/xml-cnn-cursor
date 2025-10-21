# Loss Function Analysis - Amazon-670K Training

## Overview

This document chronicles our investigation into the correct loss function implementation for XML-CNN on the Amazon-670K dataset, comparing the paper's theoretical formula against practical implementations.

---

## Paper's Specifications

**Reference:** XML-CNN Paper, Section 3.2, Equation 2

```
Loss = -1/n ∑(i=1 to n) ∑(j=1 to L) [y_ij log(σ(f_ij)) + (1-y_ij)log(1-σ(f_ij))]
```

**Key characteristics:**
- Binary Cross-Entropy with sigmoid activation
- **Averages over batch (n)**, **sums over labels (L)**
- For Amazon-670K: L = 670,091 labels
- Paper states: "BCE loss is more suited for multi-label problems"

---

## Implementation Comparison

### 1. PyTorch Default: `BCEWithLogitsLoss(reduction='mean')`

**Formula:**
```
Loss = -1/(n×L) ∑∑ BCE_ij
```

**Characteristics:**
- Averages over BOTH batch AND labels
- For Amazon-670K: divides by 670,091
- Gradient magnitude: **670K times weaker** than paper's formula

**Results (20 epochs, LR=0.001):**
- **P@1: 17.35%**
- P@3: 14.68%
- P@5: 12.49%
- Loss: ~0.0005

---

### 2. Paper's Exact Loss: `XMLCNNLoss`

**Implementation:**
```python
class XMLCNNLoss(nn.Module):
    def forward(self, logits, targets):
        bce_per_element = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        # Sum over labels, average over batch
        loss = bce_per_element.sum(dim=1).mean(dim=0)
        return loss
```

**Verification:**
- ✅ Mathematically verified against manual calculation (diff < 1e-6)
- ✅ Matches paper's Equation 2 exactly
- ✅ Gradient magnitude 670K times stronger than PyTorch default

**Results (20 epochs, LR=0.001):**
- **P@1: 4.62%** (Best at epoch 17)
- P@3: 4.22%
- P@5: 3.91%
- Loss: ~57-1048 (much higher magnitude as expected)

---

## Results Summary

| Implementation | P@1 | P@3 | P@5 | Loss Range | Gradient Scale |
|----------------|-----|-----|-----|------------|----------------|
| **Paper Target** | **93.24%** | **79.12%** | **64.15%** | - | - |
| Standard PyTorch BCE | 17.35% | 14.68% | 12.49% | 0.0005 | 1x (baseline) |
| Paper's Exact Formula | 4.62% | 4.22% | 3.91% | 57-1048 | 670,091x |

**Performance gaps:**
- Standard BCE → Paper: **75.89 percentage points**
- Exact Formula → Paper: **88.62 percentage points**
- Exact Formula → Standard BCE: **-12.73 pp** (worse!)

---

## Key Findings

### 1. **The "Correct" Loss Performs Worse**

Despite being mathematically identical to the paper's Equation 2:
- Paper's exact loss achieves only **4.62% P@1**
- Standard BCE achieves **17.35% P@1** (3.8x better)
- This is **counterintuitive** and suggests a discrepancy

### 2. **Loss Magnitude Matters**

The two losses have vastly different scales:
```
Standard BCE:  ~0.0005  (averaged over 670K labels)
Paper's exact: ~60      (summed over 670K labels)
```

With the same learning rate (0.001):
- Standard BCE: effective step size = 0.001 × 0.0005 = 0.0000005
- Paper's exact: effective step size = 0.001 × 60 = 0.06

This is a **120,000x difference** in update magnitude!

### 3. **Both Are Far From Paper's Claims**

Neither implementation approaches the paper's reported results:
- Best achieved: 17.35% vs claimed 93.24%
- Gap is **not explained** by loss function alone

---

## Hypotheses

### Why Paper's Exact Loss Underperforms

1. **Learning Rate Mismatch**
   - Paper may have used different LR for their loss scale
   - Current LR=0.001 may be too high for loss magnitude ~60
   - May need: LR = 0.001 × (0.0005/60) ≈ 0.000008

2. **Paper's Implementation vs Formula**
   - Theory (paper) ≠ Practice (actual code)
   - Authors may have used different reduction in practice
   - Common in research to simplify formulas in papers

3. **Missing Hyperparameters**
   - Paper may have additional scaling/normalization
   - Gradient clipping, warmup, or other techniques not mentioned

### Why Standard BCE Still Far From Target

1. **Dataset Preprocessing**
   - Different tokenization or vocabulary building
   - Different train/test split methodology
   - Label filtering or frequency thresholds

2. **Model Architecture Details**
   - Hidden hyperparameters not mentioned in paper
   - Initialization schemes
   - Batch normalization or other layers

3. **Evaluation Metrics**
   - Our P@K calculation may differ from paper's
   - Though we verified against standard implementations

---

## Comparison with Amazon-13K

**Amazon-13K Results (Standard BCE):**
- P@1: **92.64%** ✅ Matches paper's 92.6%!
- P@3: 77.23%
- P@5: 61.91%

**Why Amazon-13K works but Amazon-670K doesn't:**

| Aspect | Amazon-13K | Amazon-670K |
|--------|------------|-------------|
| **Labels** | 13,330 | 670,091 (50x more) |
| **BCE Loss Scale** | ~0.03 | ~0.0005 (60x smaller) |
| **Gradient Dilution** | 13K-x | 670K-x (50x worse) |
| **P@1 Result** | 92.6% ✅ | 17.35% ❌ |

The gradient dilution from standard BCE becomes **catastrophic** at 670K labels, but manageable at 13K labels.

---

## Training Details

### Configuration
```yaml
Model: XML-CNN
  Vocabulary: 50,002 words (from 2.6M unique)
  Embeddings: Word2Vec GoogleNews 300d (52.89% coverage)
  Filters: [2,3,4,5] × 128 each
  Hidden: 512
  Parameters: 360M
  GPUs: 8x H100 (DataParallel)

Training:
  Dataset: Amazon-670K (490,449 train, 153,025 test)
  Batch Size: 128 per GPU = 1,024 effective
  Max Length: 100 tokens
  Optimizer: Adam (lr=0.001, weight_decay=1e-6)
  Scheduler: ReduceLROnPlateau (factor=0.5, patience=2)
  Epochs: 20
```

### Training Progression (Paper's Exact Loss)

| Epoch | Train Loss | Val Loss | P@1 | P@3 | P@5 |
|-------|-----------|----------|-----|-----|-----|
| 1 | 1048.6 | 62.8 | 2.20% | 2.02% | 1.94% |
| 5 | 64.4 | 59.3 | 4.22% | 3.84% | 3.57% |
| 10 | 60.9 | 57.4 | 4.45% | 4.05% | 3.75% |
| 15 | 62.8 | 57.4 | 4.59% | 4.16% | 3.86% |
| 17 | 63.2 | 57.3 | **4.62%** | **4.22%** | **3.91%** |
| 20 | 67.5 | 58.2 | 4.60% | 4.18% | 3.88% |

**Observations:**
- ✅ Loss decreasing: 1048 → 57 (20x reduction)
- ✅ Metrics improving: 2.2% → 4.6% (2x improvement)
- ❌ Converging far below paper's claims
- ❌ Shows signs of plateauing after epoch 15

---

## Conclusions

### What We Learned

1. **Mathematical Correctness ≠ Practical Performance**
   - Our `XMLCNNLoss` exactly matches paper's formula
   - But performs worse than "incorrect" standard BCE
   - Suggests theory-practice gap in paper's actual implementation

2. **Gradient Scale Is Critical**
   - 670K labels cause extreme gradient dilution with standard BCE
   - But paper's loss with same LR may be too aggressive
   - Need to find the right balance

3. **Dataset Size Matters**
   - Amazon-13K: Standard BCE works perfectly (92.6%)
   - Amazon-670K: Standard BCE fails badly (17.35%)
   - The same approach doesn't scale to extreme multi-label

4. **Missing Information**
   - Paper likely omits critical implementation details
   - Need reference code or further investigation
   - Results suggest significant preprocessing differences

### Verified Implementations

✅ **Loss Functions** (`src/loss_functions.py`):
```python
class XMLCNNLoss(nn.Module):
    """Paper's exact BCE: -1/n ∑∑ BCE_ij"""
    def forward(self, logits, targets):
        bce_per_element = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        return bce_per_element.sum(dim=1).mean(dim=0)

class StandardBCELoss(nn.Module):
    """PyTorch default: -1/(n×L) ∑∑ BCE_ij"""
    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(
            logits, targets, reduction='mean'
        )
```

✅ **Mathematical Verification:**
- Manual calculation matches `XMLCNNLoss` within 1e-6 tolerance
- Gradient flow confirmed working in both implementations

---

## Next Steps

### Option A: Tune Learning Rate for Paper's Loss
- Try LR = 0.000008 (scaled for loss magnitude)
- Add learning rate warmup
- Experiment with different schedulers

### Option B: Debug Standard BCE Implementation
- Focus on 17% → 93% gap instead of 4.6% → 93%
- Investigate preprocessing differences
- Check vocabulary, tokenization, label filtering
- Verify evaluation metrics

### Option C: Find Reference Implementations
- Search GitHub for working XML-CNN code
- Check Papers With Code repositories
- Contact paper authors for clarification

---

## Recommendation

**Focus on Option B: Debug Standard BCE**

**Rationale:**
1. Standard BCE achieved 92.6% on Amazon-13K (proven to work!)
2. 17% is 4x better than "exact" formula's 4.6%
3. Paper's formula may be theoretical, not actual
4. Closing 17% → 93% gap more tractable than 4.6% → 93%

**Investigation priorities:**
1. Compare our preprocessing with paper's description
2. Verify model architecture parameters
3. Check if paper uses different train/test split
4. Look for reference implementations online
5. Test with smaller label subsets to isolate issue

---

## Files Modified

- `src/loss_functions.py` - Implemented XMLCNNLoss, StandardBCELoss
- `train_amazon670k.py` - Switched between loss implementations
- `LOSS_FUNCTION_ANALYSIS.md` - This document

**Git commits:**
- `f32c5c4`: "CRITICAL FIX: Implement paper's correct loss function"
- `70b76ec`: "Update to verified paper-exact loss implementation"

---

## References

- XML-CNN Paper: Section 3.2 (Loss Function)
- Equation 2: Binary Cross-Entropy definition
- Amazon-670K results: Table 3, reported P@1=93.24%

**Date:** October 20, 2025
**Status:** Investigation ongoing - paper's exact loss underperforms standard BCE

