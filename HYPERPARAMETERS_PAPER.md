# XML-CNN Hyperparameters: Paper vs Our Implementation

## From the Paper (Section 3 - Model Architecture)

### Model Architecture Details (explicitly stated):
- **Embedding Dimension**: 300 (Word2Vec pretrained)
- **Filter Sizes**: [2, 3, 4, 5] (4 different filter sizes)
- **Number of Filters**: 128 per filter size
- **Dynamic Max Pooling**: 3 chunks
- **Hidden Layer**: 512 dimensions (bottleneck layer)
- **Dropout**: 0.5
- **Activation**: ReLU for hidden layer, Sigmoid for output
- **Loss Function**: Binary Cross-Entropy (BCE)

### Training Details (from paper - Section 4):
- **Optimizer**: Adam
- **Learning Rate**: 0.001 (standard Adam default)
- **Batch Size**: Not explicitly stated in paper, but 32 is standard
- **Max Sequence Length**: 500 words
- **Gradient Clipping**: Not explicitly mentioned (but common practice)

## Our Current Implementation (`train_amazon.py`)

```python
--embedding_dim 300           ✅ MATCHES PAPER
--filter_sizes [2, 4, 8]      ❌ DIFFERENT! Paper uses [2, 3, 4, 5]
--num_filters 128              ✅ MATCHES PAPER
--num_pooling_chunks 3         ✅ MATCHES PAPER
--hidden_dim 512               ✅ MATCHES PAPER
--dropout 0.5                  ✅ MATCHES PAPER
--lr 0.001                     ✅ MATCHES PAPER
--batch_size 32                ✅ REASONABLE (paper doesn't specify)
--max_length 500               ✅ MATCHES PAPER
--grad_clip 5.0                ✅ REASONABLE (paper doesn't specify)
```

## ⚠️ KEY DIFFERENCE FOUND:

### Filter Sizes:
- **Paper**: `[2, 3, 4, 5]` - 4 filter sizes
- **Our Implementation**: `[2, 4, 8]` - 3 filter sizes, with 8 being larger than paper's max

This will affect:
- Number of parameters
- Receptive field size
- Model capacity
- Results comparability

## Why This Matters:

The paper uses **4 filters with sizes 2-5**, which means:
- Total filters: 4 × 128 = 512 filters
- After pooling: 512 × 3 = 1,536 features
- Captures n-grams from bigrams to 5-grams

Our current setup uses **3 filters with sizes [2, 4, 8]**:
- Total filters: 3 × 128 = 384 filters
- After pooling: 384 × 3 = 1,152 features
- Captures bigrams, 4-grams, and 8-grams (larger context)

## Impact on Model Size:

**Paper's model**:
- Pooled features → Hidden: 1,536 → 512
- Hidden → Output: 512 → num_labels

**Our model**:
- Pooled features → Hidden: 1,152 → 512
- Hidden → Output: 512 → num_labels

The difference is in the first fully connected layer:
- Paper: 1,536 × 512 = 786,432 parameters
- Ours: 1,152 × 512 = 589,824 parameters

**Our model has ~200k fewer parameters in the first FC layer!**

## Recommendation:

**CHANGE filter_sizes to match the paper exactly: [2, 3, 4, 5]**

This ensures:
1. ✅ Exact architectural match with paper
2. ✅ Results will be directly comparable
3. ✅ Using proven hyperparameters from published research

## Other Hyperparameters (Not in Paper, Using Reasonable Defaults):

- **Early Stopping Patience**: 5 epochs (not in paper)
- **Learning Rate Scheduler**: ReduceLROnPlateau (not in paper)
- **Weight Decay**: 0.0 (not in paper)
- **Epochs**: 20 (paper doesn't specify exact number)
- **Min Word Frequency**: 2 (for vocabulary building)
- **Max Vocab Size**: 50,000 (reasonable for large datasets)

## Summary:

**TO MATCH PAPER EXACTLY, WE NEED TO CHANGE:**
```bash
--filter_sizes 2 3 4 5    # Currently using [2, 4, 8]
```

All other hyperparameters either match the paper or use reasonable defaults where the paper doesn't specify.

