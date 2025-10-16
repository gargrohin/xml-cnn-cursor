# Quick Start: Training with Word2Vec

## 🎯 Goal
Reproduce XML-CNN paper results properly with pre-trained Word2Vec embeddings

## ⚡ Quick Commands

### 1. Download Word2Vec (~1.5GB, one-time)
```bash
bash scripts/download_word2vec.sh
```

### 2. Launch Training
```bash
bash scripts/train_with_word2vec.sh
```

That's it! The training will run in the background.

## 📊 What to Expect

### Previous Run (WITHOUT Word2Vec)
- P@1: 91.88%
- Training time: ~5 hours on 8x H100

### New Run (WITH Word2Vec - Paper Setup)
- P@1: Expected ~93%+ (**+1-2% improvement**)
- Training time: Similar (~5 hours on 8x H100)
- **This matches the paper's methodology**

## 📈 Monitor Progress

```bash
# Live monitoring
bash scripts/run_training_monitor.sh

# Full logs
tail -f logs/training_w2v_*.log

# Or check W&B dashboard (link shown at training start)
```

## 🛑 Stop Training

```bash
kill $(cat logs/training_pid.txt)
```

## 📁 Output Location

```
models_amazon_w2v_8xH100/
├── best_model.pt          # Best model checkpoint
└── checkpoint_epoch_*.pt   # Per-epoch checkpoints
```

## ❓ Why Word2Vec Matters

The paper uses pre-trained Word2Vec. Without it, our embeddings:
- ❌ Start from random initialization
- ❌ Lack semantic knowledge
- ❌ Need more training to learn word relationships

With Word2Vec:
- ✅ Pre-trained on 100B words (Google News)
- ✅ 3M words with semantic relationships
- ✅ Better generalization from the start
- ✅ Matches paper's exact setup

## 🔧 Advanced Usage

### Manual Training Command
```bash
python train_amazon.py \
    --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz \
    --batch_size 128 \
    --epochs 20 \
    --device auto
```

### Dry Run (Test Mode)
```bash
python train_amazon.py \
    --word2vec_path embeddings/GoogleNews-vectors-negative300.bin.gz \
    --test_mode \
    --test_samples 1000
```

## 📝 Key Files

- `WORD2VEC_SETUP.md` - Detailed setup guide
- `RESULTS.md` - Training results and comparisons
- `PROJECT_LOG.md` - Complete development history

---

**Ready to train!** Just run: `bash scripts/train_with_word2vec.sh`


