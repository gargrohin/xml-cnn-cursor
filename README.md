# XML-CNN Implementation

PyTorch implementation of XML-CNN (Deep Learning for Extreme Multi-label Text Classification) from scratch.

## ⚠️ Current Status: DATA ACQUISITION PHASE

**Goal**: Reproduce results from "Deep Learning for Extreme Multi-label Text Classification" paper

**Blocker**: The paper uses **raw text documents** as input, but we currently have **BOW TF-IDF features**. 

🚨 **Action Required**: Need to obtain raw text data to proceed with reproduction.

See **[CURRENT_STATUS_SUMMARY.md](CURRENT_STATUS_SUMMARY.md)** for immediate status and **[DATA_ACQUISITION_PLAN.md](DATA_ACQUISITION_PLAN.md)** for strategy.

---

## 📋 Project Overview

This project aims to:
1. ✅ Reproduce XML-CNN model architecture
2. ✅ Implement complete training/evaluation pipeline
3. ✅ Document the complete process, challenges, and solutions
4. ⏳ **Obtain raw text datasets** (current blocker)
5. ⏳ Train and evaluate on benchmark datasets
6. ⏳ Reproduce paper results

**📝 For detailed project progress, findings, and technical decisions, see [PROJECT_LOG.md](PROJECT_LOG.md)**

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create conda environment
conda create -n xmlcnn python=3.9
conda activate xmlcnn

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

Place your dataset files in the `data/` directory:
```
data/RCV1/
  ├── rcv1x_train.txt
  └── rcv1x_test.txt
```

### 3. Train Model

For bag-of-words features (TF-IDF):
```bash
python train_bow.py \
    --data_dir data/RCV1 \
    --model_type simple \
    --batch_size 32 \
    --epochs 20 \
    --device mps  # or 'cuda' or 'cpu'
```

### 4. Evaluate Model

```bash
python evaluate.py \
    --dataset RCV1 \
    --model_path models_bow/best_model.pt \
    --device mps
```

## 📁 Project Structure

```
├── data/                      # Dataset files
├── src/                       # Source code
│   ├── model_bow.py          # BOW-adapted models
│   ├── data_loader_bow.py    # Custom data loaders
│   ├── metrics.py            # Evaluation metrics
│   └── trainer.py            # Training utilities
├── train_bow.py              # Training script for BOW
├── evaluate.py               # Evaluation script
├── test_data_loading.py      # Data loading diagnostics
├── requirements.txt          # Python dependencies
├── PROJECT_LOG.md            # Detailed project log (READ THIS!)
└── README.md                 # This file
```

## 🔬 Key Implementation Details

### Dataset
- **Current**: RCV1 extended version
  - 623,847 training samples
  - 155,962 test samples
  - 47,236 features (TF-IDF)
  - 2,456 labels

### Model Architecture Options

**1. XMLCNN_BOW** (CNN-based):
- Linear projection from BOW to embedding space
- Multiple conv layers with different filter sizes
- Dynamic max pooling
- Hidden bottleneck layer
- Sigmoid output for multi-label

**2. XMLCNN_BOW_Simple** (MLP-based):
- Linear projection from BOW to embedding space
- Multiple dense layers
- Simpler architecture for BOW features

### Key Adaptations
- Original paper uses raw text → we use TF-IDF BOW features
- Original uses word embeddings → we use linear projection
- Handles extreme sparsity (99.26% sparse features)

## 📊 Evaluation Metrics

- **Precision@K**: Top-K prediction accuracy
- **NDCG@K**: Normalized Discounted Cumulative Gain
- Evaluated at K = 1, 3, 5

## 🛠️ Utilities

### Test Data Loading
```bash
python test_data_loading.py
```

Performs comprehensive data loading tests:
- File format validation
- Loading performance
- Statistics computation
- PyTorch integration test

### Download Additional Datasets
```bash
python download_datasets_improved.py --list
python download_datasets_improved.py --info RCV1
```

## ⚙️ Configuration

Key hyperparameters (see `train_bow.py --help` for all options):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_type` | `simple` | Model architecture (`simple` or `cnn`) |
| `--embedding_dim` | 300 | Embedding dimension |
| `--hidden_dim` | 512 | Hidden layer size |
| `--batch_size` | 32 | Batch size |
| `--lr` | 1e-3 | Learning rate |
| `--dropout` | 0.5 | Dropout probability |
| `--epochs` | 20 | Number of epochs |

## 📖 Documentation

- **[PROJECT_LOG.md](PROJECT_LOG.md)**: Comprehensive log of problems, solutions, and decisions
- **[xml_cnn.md](xml_cnn.md)**: Original research paper
- **requirements.txt**: Python dependencies

## 🔍 Known Issues & Limitations

1. **Dataset Mismatch**: Our RCV1 has 2,456 labels vs 103 in paper
2. **Input Format**: Using BOW instead of raw text (architecture adapted)
3. **Memory Usage**: Dense conversion of sparse features requires ~6MB per batch
4. **Results**: Not directly comparable to paper due to different input format

See [PROJECT_LOG.md](PROJECT_LOG.md) for detailed analysis of all issues and solutions.

## 📝 Development Log

All findings, problems, solutions, and technical decisions are documented in real-time in [PROJECT_LOG.md](PROJECT_LOG.md).

## 🔗 References

- **Original Paper**: "Deep Learning for Extreme Multi-label Text Classification"
- **Extreme Classification Repository**: http://manikvarma.org/downloads/XC/XMLRepository.html

## 📄 License

MIT License

---

**Note**: This is a research reproduction project. Results may differ from the original paper due to dataset and input format differences. See PROJECT_LOG.md for complete analysis.
