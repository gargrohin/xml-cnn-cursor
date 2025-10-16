# Word2Vec Embeddings Setup

## Why Word2Vec is Critical

The XML-CNN paper **explicitly uses pre-trained 300-dimensional Word2Vec embeddings** (GoogleNews-vectors-negative300). Our initial training run used random initialized embeddings, which is a **significant deviation** from the paper and likely explains the performance gap.

## Quick Start

### Option 1: Automatic Download (Recommended)

```bash
# Download Word2Vec embeddings (~1.5GB)
bash scripts/download_word2vec.sh

# Train with Word2Vec
bash scripts/train_with_word2vec.sh
```

### Option 2: Manual Download

1. **Download from Google Drive:**
   - Link: https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit
   - File: `GoogleNews-vectors-negative300.bin.gz` (~1.5GB)

2. **Place in embeddings directory:**
   ```bash
   mkdir -p embeddings
   mv GoogleNews-vectors-negative300.bin.gz embeddings/
   ```

3. **Train with embeddings:**
   ```bash
   python train_amazon.py --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz
   ```

## What the Embeddings Provide

- **Pre-trained on Google News corpus** (~100 billion words)
- **300-dimensional dense vectors** for ~3 million words/phrases
- **Semantic relationships** captured through word2vec skip-gram model
- **Better generalization** than random initialization

## Training Comparison

| Configuration | P@1 (Expected) | Status |
|---------------|----------------|--------|
| **Random Init (our first run)** | **91.88%** | ✅ Completed |
| **Word2Vec (paper setup)** | ~93%+ | 🔄 Ready to run |

The Word2Vec embeddings should improve:
- **Top-k precision** (P@1, P@3, P@5)
- **NDCG scores** 
- **Generalization** to unseen words
- **Training stability** and convergence speed

## Technical Details

### Embedding Loading Process

1. **Build vocabulary** from training data (50K words)
2. **Load Word2Vec** model (3M pre-trained vectors)
3. **Match vocabulary** words to pre-trained vectors
4. **Initialize embedding matrix**:
   - Words in Word2Vec: Use pre-trained vector
   - OOV words: Random initialization (-0.1 to 0.1)
   - Padding token: Zero vector

### Expected Coverage

With a 50K vocabulary built from AmazonCat-13K:
- **Expected coverage**: 70-85% of words
- **~35K-42K words** will have pre-trained embeddings
- **~8K-15K words** will use random initialization
- Coverage varies by domain (product reviews vs. news corpus)

## File Structure

```
xml-cnn-cursor/
├── embeddings/                              # Embeddings directory
│   └── GoogleNews-vectors-negative300.bin.gz  # Word2Vec file (~1.5GB)
├── scripts/
│   ├── download_word2vec.sh                 # Auto-download script
│   └── train_with_word2vec.sh               # Training script
└── train_amazon.py                          # Main training (--word2vec_path flag)
```

## Command Line Usage

### Basic Training with Word2Vec

```bash
python train_amazon.py --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz
```

### Full Configuration Example

```bash
python train_amazon.py \
    --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz \
    --data_dir data/AmazonCat-13K.raw \
    --batch_size 128 \
    --epochs 20 \
    --device cuda \
    --save_dir models_amazon_w2v_8xH100 \
    --wandb_run_name amazoncat13k-with-word2vec
```

### Dry Run Test

```bash
python train_amazon.py \
    --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz \
    --test_mode \
    --test_samples 1000
```

## Troubleshooting

### "Word2Vec file not found" Error

```bash
# Check if file exists
ls -lh embeddings/GoogleNews-vectors-negative300.bin.gz

# If not, download it
bash scripts/download_word2vec.sh
```

### Memory Issues During Loading

The Word2Vec file is large (~1.5GB). Loading requires ~3-4GB RAM. If you encounter memory issues:
1. Close other applications
2. Use a machine with more RAM
3. The loading happens once at startup, then memory is freed

### Slow Loading

First-time loading takes ~2-5 minutes:
- Reading compressed .bin.gz file
- Building vocabulary index
- Matching words

This is normal and only happens once per training run.

## Performance Impact

### With Random Embeddings (Previous Run)
- **P@1**: 91.88%
- **P@3**: 73.95%
- **P@5**: 58.16%
- **Training time**: ~5 hours on 8x H100

### Expected with Word2Vec (Paper Setup)
- **P@1**: ~93%+ (estimated +1-2% improvement)
- **P@3**: ~76%+ (estimated +2-3% improvement)
- **P@5**: ~60%+ (estimated +2-3% improvement)
- **Training time**: Similar (~5 hours on 8x H100)

The Word2Vec embeddings provide better semantic initialization, leading to:
- Faster convergence
- Better generalization
- Improved multi-label prediction accuracy

## References

- **Word2Vec Paper**: Mikolov et al., "Efficient Estimation of Word Representations in Vector Space" (2013)
- **XML-CNN Paper**: Liu et al., "Deep Learning for Extreme Multi-label Text Classification" (2017)
- **Pre-trained Vectors**: Google News Word2Vec (trained on ~100B words)

---

**Last Updated**: 2025-10-16  
**Status**: ✅ Implementation Complete - Ready for Training


