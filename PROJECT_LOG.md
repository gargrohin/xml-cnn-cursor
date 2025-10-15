# XML-CNN Implementation Project Log

**Project Goal**: Reproduce the XML-CNN paper results from scratch, understanding the complete pipeline from data loading to model training and evaluation.

**Date Started**: October 12, 2025

---

## Table of Contents
1. [Initial Understanding](#initial-understanding)
2. [Dataset Investigation](#dataset-investigation)
3. [Problems Encountered](#problems-encountered)
4. [Solutions Implemented](#solutions-implemented)
5. [Current Status](#current-status)
6. [Next Steps](#next-steps)

---

## Initial Understanding

### Paper Overview: XML-CNN
- **Paper**: "Deep Learning for Extreme Multi-label Text Classification"
- **Method**: XML-CNN (Extreme Multi-label CNN)
- **Task**: Extreme Multi-label Text Classification (XMTC)
- **Key Innovation**: Using CNNs with dynamic max-pooling for handling extreme label spaces

### Expected Architecture
1. **Word Embedding Layer**: Converts text to dense embeddings
2. **Convolutional Layers**: Multiple filter sizes (2, 4, 8)
3. **Dynamic Max Pooling**: Pools top-k features per filter
4. **Hidden Bottleneck Layer**: Dense layer for dimension reduction
5. **Sigmoid Output**: Multi-label classification with BCE loss

### Datasets Mentioned in Paper
The paper evaluates on 6 benchmark datasets:
1. **RCV1**: 103 labels (according to paper)
2. **EUR-Lex**: 3,865 labels
3. **Amazon-12K**: 12,277 labels
4. **Wiki-30K**: 29,947 labels
5. **Amazon-670K**: 670,091 labels
6. **Wiki-500K**: 501,069 labels

---

## Dataset Investigation

### RCV1 Dataset Analysis

#### What We Expected (from paper)
- **Labels**: 103
- **Train samples**: 23,149
- **Test samples**: 781,265
- **Input**: Raw text documents

#### What We Actually Got

**File Location**: `/Users/rohin.garg/Documents/cursor_xml-cnn/data/RCV1/`

**Files Present**:
```
rcv1x_train.txt  (663 MB)
rcv1x_test.txt   (167 MB)
```

**File Format Discovery**:

Using command: `head -n 1 rcv1x_train.txt`
```
623847 47236 2456
```

This means:
- **623,847 samples** (NOT 23,149 as paper stated!)
- **47,236 features** (vocabulary size)
- **2,456 labels** (NOT 103 as paper stated!)

**Data Line Format**:
```
label1,label2,label3 feat_idx:value feat_idx:value feat_idx:value ...
```

Example from line 2:
```
2187 1522:0.107310 2292:0.101900 2620:0.234280 ...
```

**Test File Header**:
```
155962 47236 2456
```
- **155,962 test samples** (NOT 781,265 as paper stated!)
- Same feature and label dimensions as training

---

## Problems Encountered

### Problem 1: Dataset Dimension Mismatch ⚠️

**Issue**: The RCV1 dataset we downloaded has completely different dimensions than reported in the paper.

**Paper Stats**:
- Train: 23,149 samples
- Test: 781,265 samples  
- Labels: 103

**Our Dataset Stats**:
- Train: 623,847 samples
- Test: 155,962 samples
- Labels: 2,456

**Analysis**: 
- This appears to be a different version or split of RCV1
- The label count (2,456) suggests this is the **extended RCV1** dataset with more granular hierarchical labels
- The sample counts are inverted compared to paper (we have more train, less test)
- This might be the "RCV1-v2" or "RCV1-X" variant used in extreme classification benchmarks

**Hypothesis**: The extreme classification repository (http://manikvarma.org/downloads/XC/XMLRepository.html) may provide multiple versions of RCV1. We likely downloaded the extended version.

**Impact**: 
- ✅ Good: More training data should improve model performance
- ⚠️ Concerning: Results won't be directly comparable to paper
- ⚠️ Concerning: 2,456 labels is 23x more labels - much harder task

---

### Problem 2: Missing Raw Text 📄

**Issue**: The paper's XML-CNN uses **raw text** as input, but our dataset only contains **bag-of-words (BOW) TF-IDF features**.

**Expected Input Format** (from paper):
```
"The company announced record profits in Q3 2023..."
```

**Actual Input Format** (what we have):
```
feature_1522:0.107310 feature_2292:0.101900 feature_2620:0.234280 ...
```

**Analysis**:
- The features are pre-computed TF-IDF (Term Frequency-Inverse Document Frequency) values
- Feature indices correspond to words in the vocabulary (47,236 words)
- Values are continuous (not binary), representing TF-IDF scores
- This is a **sparse representation** - only non-zero features are stored
- Average ~350 non-zero features per document (based on file size estimates)

**Why This Is A Problem**:
1. **CNN expects sequences**: Original XML-CNN processes word sequences
2. **Embedding layer won't work**: We can't embed word IDs from BOW features
3. **Architecture mismatch**: Dynamic pooling designed for variable-length text sequences

---

### Problem 3: LibSVM Multi-label Format Complexity 🔧

**Issue**: The data is in LibSVM multi-label format, which requires special handling.

**Format Quirks**:
1. **Header line**: Contains dimensions (samples, features, labels)
2. **Label prefix**: Each line starts with comma-separated labels
3. **Sparse features**: Only non-zero features are listed
4. **Zero-based indexing**: Feature and label indices start at 0

**Challenge**: Standard text processing tools don't handle this format natively.

---

### Problem 4: Terminal/Shell Output Issues 🖥️

**Issue**: When running Python scripts, terminal commands return no output or empty results.

**Symptoms**:
```bash
$ python test_script.py
$ # No output at all
```

**Attempted Solutions**:
1. Using `python` directly - command not found
2. Using conda environment path - path doesn't exist
3. Redirecting stderr - still no output

**Current Status**: Unable to run verification scripts to test data loading.

**Suspected Causes**:
- Shell environment issues
- Conda environment not properly activated
- Python path misconfigured
- Output buffering issues

---

## Solutions Implemented

### Solution 1: Adapter Model for BOW Input 🏗️

**Created**: `src/model_bow.py`

**Approach**: Since we have BOW features instead of raw text, I created adapted model architectures:

#### Architecture 1: `XMLCNN_BOW`
Attempts to preserve CNN architecture while working with BOW:

```python
BOW Input (47,236 features)
    ↓
Linear Projection → Embedding Space (300-dim)
    ↓
Batch Normalization + ReLU
    ↓
Reshape to Pseudo-Sequence (replicate for conv compatibility)
    ↓
Multiple Conv1D Layers (filter sizes: 2, 4, 8)
    ↓
Batch Normalization + ReLU per conv
    ↓
Dynamic Max Pooling (pool_size=4)
    ↓
Concatenate All Filters
    ↓
Hidden Layer (512-dim)
    ↓
Batch Normalization + ReLU
    ↓
Output Layer (2,456 labels)
    ↓
Sigmoid Activation (via BCEWithLogitsLoss)
```

**Key Adaptations**:
- Replace word embedding with **linear projection** from BOW space to embedding space
- Create pseudo-sequence by replicating embedding to satisfy conv requirements
- Preserve dynamic max-pooling from original architecture
- Use same bottleneck structure

#### Architecture 2: `XMLCNN_BOW_Simple`
Simplified feed-forward approach for BOW:

```python
BOW Input (47,236 features)
    ↓
Linear Projection → Embedding Space (300-dim)
    ↓
Multiple Dense Layers (512 → 256)
    ↓
Batch Normalization + ReLU + Dropout
    ↓
Output Layer (2,456 labels)
```

**Rationale**: 
- BOW features already capture word co-occurrence
- May not need convolution since sequence information is lost
- Simpler architecture might be more suitable for sparse BOW input
- Faster training and fewer parameters

---

### Solution 2: Custom Data Loader 📊

**Created**: `src/data_loader_bow.py`

**Components**:

#### 1. `read_sparse_data()` Function
Handles LibSVM multi-label format:
- Reads header to get dimensions
- Uses sklearn's `load_svmlight_file()` with `multilabel=True`
- Converts label lists to sparse matrix
- Returns features and labels in CSR format

#### 2. `BOWDataset` Class
PyTorch Dataset for dense BOW:
```python
- Input: Sparse feature matrix, sparse label matrix
- __getitem__: Returns (dense_features, dense_labels) as tensors
- Handles sparse-to-dense conversion
- Optional vocabulary size limiting
```

#### 3. `BOWSequenceDataset` Class
Experimental: Converts BOW to pseudo-sequences:
```python
- Repeats words based on TF-IDF weights
- Creates fixed-length sequences (padding/truncating)
- Allows using sequence-based models
```

**Not currently using this - sticking with dense BOW for now**

#### 4. `load_bow_data()` Function
High-level loader:
- Loads both train and test files
- Prints statistics
- Returns features and labels as sparse matrices

#### 5. `create_bow_dataloaders()` Function
Creates PyTorch DataLoaders:
- Wraps datasets
- Configures batching, shuffling
- Returns train and test loaders

---

### Solution 3: BOW-Specific Training Script 🏃

**Created**: `train_bow.py`

**Features**:
1. **Argument Parsing**: Comprehensive config for all hyperparameters
2. **Device Selection**: Auto-detects CUDA/MPS/CPU
3. **Data Loading**: Uses custom BOW data loader
4. **Model Creation**: Factory function for model selection
5. **Training Loop**:
   - BCE with logits loss
   - Adam optimizer
   - Learning rate scheduling (ReduceLROnPlateau)
   - Gradient clipping
   - Early stopping
6. **Evaluation**: 
   - Precision@K (K=1,3,5)
   - NDCG@K (K=1,3,5)
7. **Checkpointing**: Saves best model and periodic checkpoints

**Usage**:
```bash
python train_bow.py \
    --data_dir data/RCV1 \
    --model_type simple \
    --batch_size 32 \
    --epochs 20 \
    --device mps
```

---

### Solution 4: Diagnostic Test Scripts 🔬

**Created**: `test_data_loading.py`

**Purpose**: Comprehensive testing of data loading pipeline

**Tests**:
1. **Manual Format Inspection**: Parse file directly, examine structure
2. **Sklearn Loading**: Test load_svmlight_file()
3. **Sparse Label Conversion**: Convert to CSR matrix
4. **Custom Loader**: Test our data_loader_bow module
5. **PyTorch DataLoader**: Verify end-to-end pipeline

**Expected Output**: (Not yet verified due to shell issues)
- File statistics
- Sample data examples
- Loading times
- Memory usage
- Tensor shapes

---

## Current Status

### ✅ Completed
1. **Paper Understanding**: Read and understood XML-CNN architecture
2. **Dataset Acquired**: Downloaded RCV1 dataset (663MB + 167MB)
3. **Format Analysis**: Understood LibSVM multi-label format
4. **Problem Identification**: Documented all major issues
5. **Model Adaptation**: Created BOW-compatible models
6. **Data Loader**: Implemented custom loader for LibSVM format
7. **Training Script**: Complete training pipeline with evaluation

### ⏳ In Progress
1. **Data Loading Verification**: Cannot run test scripts due to shell issues
2. **Model Testing**: Cannot verify model forward pass
3. **Dataset Statistics**: Cannot compute actual statistics

### ❌ Blocked
1. **Python Execution**: Terminal commands not producing output
2. **Data Verification**: Cannot confirm data loads correctly
3. **Training**: Cannot start training until data loading verified

---

## Technical Decisions & Trade-offs

### Decision 1: Use BOW Features (Not Ideal, But Necessary)
**Reason**: Only data format available
**Trade-off**: 
- ❌ Loses sequential information that CNNs excel at
- ❌ Can't use word embeddings (Word2Vec, GloVe)
- ❌ Results won't match paper (different input representation)
- ✅ Still allows multi-label classification
- ✅ TF-IDF features are informative

### Decision 2: Adapt CNN vs Pure MLP
**Choice**: Created both options
**Rationale**:
- CNN version tries to stay faithful to paper
- MLP version may be more appropriate for BOW
- Will experiment with both during training

### Decision 3: Dense vs Sparse Tensors
**Choice**: Convert to dense for model input
**Reason**:
- PyTorch sparse tensor support limited
- Batch processing easier with dense
- GPU operations faster on dense
**Trade-off**:
- Higher memory usage (47,236 features per sample)
- May need to reduce vocabulary size

### Decision 4: Keep Extended RCV1 Dataset
**Choice**: Proceed with 2,456 label version
**Rationale**:
- Already downloaded (830 MB)
- More challenging task tests model better
- Still allows validation of implementation
- Can download smaller version later if needed

---

## Interesting Observations

### Observation 1: Dataset Repository Variants
The extreme classification repository appears to host multiple versions of each dataset:
- **RCV1-v2**: Original with 103 topics
- **RCV1-X**: Extended with 2,456+ labels
- Different train/test splits for different use cases

This explains the dimension mismatch with the paper.

### Observation 2: TF-IDF Feature Quality
The BOW features are **TF-IDF weighted**, not raw counts:
```
feature_2620:0.234280  # TF-IDF score, not count
```

This is actually **better** for classification than raw counts because:
- Downweights common words
- Upweights discriminative words
- Already normalized

### Observation 3: Extreme Sparsity
With 47,236 features and average ~350 non-zero per document:
```
Sparsity = 1 - (350 / 47,236) = 99.26% sparse
```

This extreme sparsity is both:
- ✅ Good: Efficient storage in CSR format
- ⚠️ Challenging: Dense conversion uses 135x more memory

**Memory Calculation**:
- 1 sample sparse: ~350 values × 8 bytes = 2.8 KB
- 1 sample dense: 47,236 × 4 bytes = 189 KB
- Batch of 32: 6 MB (significant GPU memory per batch)

### Observation 4: Label Imbalance Likely
With 2,456 labels and average ~3-4 labels per sample:
```
Total label assignments: ~2.5 million (assuming 4 labels × 623k samples)
Average per label: ~1,000 samples
```

Some labels likely have:
- Very few samples (< 10) - hard to learn
- Very many samples (> 10,000) - will dominate loss

This suggests we may need:
- Class weighting or focal loss
- Label-wise evaluation (per-label metrics)
- Handling of rare labels

---

## Next Steps

### Immediate (Blocking)
1. ✅ **Create this project log document**
2. 🔄 **Resolve Python execution issue**
   - Find correct conda environment path
   - Test basic Python command
   - Verify package installations
3. **Run data loading tests**
   - Execute `test_data_loading.py`
   - Verify data loads correctly
   - Document actual statistics
4. **Test model instantiation**
   - Run `src/model_bow.py` test code
   - Verify forward pass works
   - Check memory usage

### Short-term
5. **Compute detailed dataset statistics**
   - Label distribution
   - Feature frequency
   - Sample length distribution
   - Label co-occurrence patterns
6. **Baseline training run**
   - Train simple model for 1-2 epochs
   - Verify training loop works
   - Check for NaN/Inf issues
   - Monitor memory usage
7. **Model debugging**
   - Check gradient flow
   - Verify loss decreases
   - Inspect predictions

### Medium-term
8. **Hyperparameter tuning**
   - Learning rate search
   - Batch size optimization
   - Regularization tuning
9. **Full training run**
   - Train to convergence
   - Evaluate on test set
   - Compare P@K and NDCG@K
10. **Model comparison**
    - CNN vs MLP architecture
    - Different hidden dimensions
    - Different pooling strategies

### Long-term
11. **Optimization**
    - Vocabulary reduction strategies
    - Mixed precision training
    - Gradient accumulation for larger batches
12. **Advanced techniques**
    - Label attention mechanisms
    - Hierarchical label structure
    - Ensemble methods
13. **Documentation**
    - Final results report
    - Comparison with paper
    - Lessons learned

---

## Questions to Investigate

1. **Can we find the original 103-label RCV1?**
   - Check alternate download sources
   - Look for specific version identifiers
   
2. **Is there any way to get raw text?**
   - Original Reuters corpus
   - Reconstruct from feature indices?
   - Alternative datasets with text

3. **What's the optimal vocabulary size?**
   - Can we reduce from 47,236?
   - Feature selection methods?
   - Impact on performance?

4. **Should we handle label hierarchy?**
   - Are the 2,456 labels hierarchical?
   - Can we exploit structure?
   - Does paper mention this?

5. **What are reasonable baseline metrics?**
   - What's random performance with 2,456 labels?
   - Simple baselines (logistic regression, SVM)?
   - State-of-the-art for this specific dataset?

---

## References & Resources

### Papers
- XML-CNN Paper: "Deep Learning for Extreme Multi-label Text Classification"
- Extreme Classification Survey papers

### Code Repositories
- pyxclib: `/Users/rohin.garg/Documents/pyxclib`
- Our implementation: `/Users/rohin.garg/Documents/cursor_xml-cnn`

### Data Sources
- Extreme Classification Repository: http://manikvarma.org/downloads/XC/XMLRepository.html
- RCV1 Original: Reuters Corpus Volume 1

### Useful Tools
- sklearn.datasets.load_svmlight_file: Multi-label LibSVM loading
- scipy.sparse: Efficient sparse matrix operations
- PyTorch DataLoader: Batched data loading

---

## Lessons Learned

### Dataset Acquisition
- ⚠️ Always verify dataset dimensions match paper before starting
- ⚠️ Check if multiple versions exist in repository
- ⚠️ Understand data format before designing architecture
- ✅ Large files (>500MB) indicate substantial dataset

### Architecture Design
- ⚠️ Input representation fundamentally affects architecture choices
- ✅ Creating multiple variants allows experimentation
- ✅ Simpler baseline often better starting point than complex model

### Development Process
- ✅ Diagnostic scripts save debugging time
- ✅ Incremental testing better than end-to-end
- ✅ Document problems as they arise
- ⚠️ Shell environment issues can block progress

---

## Appendix: File Structure

```
cursor_xml-cnn/
├── data/
│   └── RCV1/
│       ├── rcv1x_train.txt (663 MB)
│       └── rcv1x_test.txt (167 MB)
├── src/
│   ├── __init__.py
│   ├── model.py (original - for raw text)
│   ├── model_bow.py (adapted for BOW features)
│   ├── data_utils.py (original)
│   ├── data_loader_bow.py (custom BOW loader)
│   ├── metrics.py
│   └── trainer.py
├── train.py (original)
├── train_bow.py (adapted for BOW)
├── evaluate.py
├── test_data_loading.py (diagnostic)
├── test_load_simple.py (diagnostic)
├── test_mps.py (diagnostic)
├── requirements.txt
├── README.md
├── USAGE.md
├── STATUS.md
├── DATASETS_SUMMARY.md
├── DATASET_DOWNLOAD_GUIDE.md
└── PROJECT_LOG.md (this file)
```

---

## Update Log

### October 12, 2025 - Directory Cleanup
**Action**: Cleaned up project directory by removing redundant files
**Removed**:
- 8 redundant markdown documentation files (START_HERE.md, STATUS.md, SETUP_COMPLETE.md, etc.)
- 5 temporary test scripts (test_load_simple.py, test_mps.py, verify_setup.py, etc.)
- 1 superseded download script

**Kept**:
- README.md - Project overview
- PROJECT_LOG.md - This comprehensive log
- xml_cnn.md - Original paper
- test_data_loading.py - Essential diagnostic tool
- All training and evaluation scripts
- All source code in src/

**Rationale**: 
- Too many overlapping documentation files causing confusion
- Consolidate all project information into PROJECT_LOG.md
- Keep directory clean and navigable
- Easier for others to understand project structure

**Result**: Clean, organized directory with clear purpose for each file. See DIRECTORY_STRUCTURE.md for complete layout.

---

**Last Updated**: October 12, 2025
**Status**: Directory cleaned, data loading implementation complete, verification pending

