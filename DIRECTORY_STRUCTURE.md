# Directory Structure

## Root Files

### Documentation
- **README.md** - Project overview and quick start guide
- **PROJECT_LOG.md** - Detailed log of problems, findings, and solutions (MAIN DOCUMENTATION)
- **xml_cnn.md** - Original research paper text
- **requirements.txt** - Python dependencies

### Training & Evaluation Scripts
- **train_bow.py** - Main training script for BOW features (USE THIS)
- **train.py** - Original training script (for raw text, not currently used)
- **evaluate.py** - Model evaluation script
- **test_data_loading.py** - Diagnostic script for data loading

### Utility Scripts
- **download_datasets_improved.py** - Dataset download helper
- **preprocess_data.py** - Data preprocessing utilities

## Source Code (`src/`)
```
src/
├── __init__.py
├── data_loader_bow.py    # Custom BOW data loader (ACTIVE)
├── data_utils.py          # Original data utilities
├── metrics.py             # P@K and NDCG@K metrics
├── model_bow.py           # BOW-adapted models (ACTIVE)
├── model.py               # Original model (for raw text)
└── trainer.py             # Training utilities
```

## Data (`data/`)
```
data/
├── RCV1/
│   ├── rcv1x_train.txt   # 663 MB - Training data
│   └── rcv1x_test.txt    # 167 MB - Test data
└── [other datasets...]    # Additional downloaded datasets
```

## Models (`models/` and `models_bow/`)
- Saved model checkpoints
- Best performing models
- Created during training

## Key Files by Purpose

### To Start Training
1. Read: `PROJECT_LOG.md` (understand the current state)
2. Run: `python test_data_loading.py` (verify data loads correctly)
3. Train: `python train_bow.py --data_dir data/RCV1 --model_type simple`

### To Understand Implementation
1. `PROJECT_LOG.md` - All problems and solutions
2. `src/model_bow.py` - Model architectures
3. `src/data_loader_bow.py` - Data loading pipeline
4. `src/metrics.py` - Evaluation metrics

### To Modify Training
- `train_bow.py` - Training loop and hyperparameters
- `src/model_bow.py` - Model architecture
- `src/trainer.py` - Training utilities

## Removed Files (Cleanup)
The following redundant files were removed:
- ❌ DATASET_DOWNLOAD_GUIDE.md
- ❌ DATASETS_SUMMARY.md
- ❌ IMPLEMENTATION_NOTES.md
- ❌ QUICK_REFERENCE.md
- ❌ SETUP_COMPLETE.md
- ❌ START_HERE.md
- ❌ STATUS.md
- ❌ USAGE.md
- ❌ test_load_simple.py
- ❌ test_mps.py
- ❌ verify_setup.py
- ❌ example.py
- ❌ download_datasets.py

All information consolidated into **PROJECT_LOG.md** and **README.md**.

