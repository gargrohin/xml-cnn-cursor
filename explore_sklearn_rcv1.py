#!/usr/bin/env python
"""
Explore sklearn's RCV1 dataset to see if it contains raw text
"""
import os
from sklearn.datasets import fetch_rcv1
import numpy as np

print("=" * 80)
print("SKLEARN RCV1 DATASET EXPLORATION")
print("=" * 80)
print()

print("Downloading/loading RCV1 dataset from sklearn...")
print("(This may take a few minutes on first run)")
print()

try:
    rcv1 = fetch_rcv1(subset='all', download_if_missing=True)
    
    print("✓ Dataset loaded successfully!")
    print()
    
    print("-" * 80)
    print("Dataset Attributes:")
    print("-" * 80)
    for attr in dir(rcv1):
        if not attr.startswith('_'):
            print(f"  - {attr}")
    print()
    
    print("-" * 80)
    print("Dataset Statistics:")
    print("-" * 80)
    
    # Check what data we have
    if hasattr(rcv1, 'data'):
        print(f"✓ Has 'data' attribute")
        print(f"  Type: {type(rcv1.data)}")
        print(f"  Shape: {rcv1.data.shape}")
        print(f"  Dtype: {rcv1.data.dtype}")
        print(f"  Sparsity: {1 - rcv1.data.nnz / (rcv1.data.shape[0] * rcv1.data.shape[1]):.4f}")
        print()
        
        # Check first sample
        first_sample = rcv1.data[0]
        print(f"  First sample non-zero elements: {first_sample.nnz}")
        print(f"  First sample type: {type(first_sample)}")
        print()
    
    if hasattr(rcv1, 'target'):
        print(f"✓ Has 'target' attribute")
        print(f"  Type: {type(rcv1.target)}")
        print(f"  Shape: {rcv1.target.shape}")
        print(f"  Number of labels: {rcv1.target.shape[1]}")
        print(f"  Avg labels per sample: {rcv1.target.sum(axis=1).mean():.2f}")
        print()
    
    if hasattr(rcv1, 'sample_id'):
        print(f"✓ Has 'sample_id' attribute")
        print(f"  Number of samples: {len(rcv1.sample_id)}")
        print(f"  First 5 IDs: {rcv1.sample_id[:5]}")
        print()
    
    if hasattr(rcv1, 'target_names'):
        print(f"✓ Has 'target_names' attribute")
        print(f"  Number of categories: {len(rcv1.target_names)}")
        print(f"  First 10 categories: {rcv1.target_names[:10].tolist()}")
        print()
    
    if hasattr(rcv1, 'feature_names'):
        print(f"✓ Has 'feature_names' attribute")
        print(f"  Number of features: {len(rcv1.feature_names)}")
        print(f"  First 10 features: {rcv1.feature_names[:10].tolist()}")
        print()
    
    print("-" * 80)
    print("Checking for Raw Text:")
    print("-" * 80)
    
    # Check if there's any text data
    has_text = False
    text_attrs = ['raw_text', 'text', 'documents', 'corpus', 'raw_documents']
    
    for attr in text_attrs:
        if hasattr(rcv1, attr):
            print(f"✓ Found '{attr}' attribute!")
            has_text = True
            val = getattr(rcv1, attr)
            print(f"  Type: {type(val)}")
            if hasattr(val, 'shape'):
                print(f"  Shape: {val.shape}")
            elif hasattr(val, '__len__'):
                print(f"  Length: {len(val)}")
            print()
    
    if not has_text:
        print("❌ No raw text attributes found")
        print()
        print("Available attributes:")
        for attr in sorted(dir(rcv1)):
            if not attr.startswith('_'):
                print(f"  - {attr}")
        print()
    
    print("-" * 80)
    print("DESCR (Dataset Description):")
    print("-" * 80)
    if hasattr(rcv1, 'DESCR'):
        print(rcv1.DESCR)
    print()
    
    print("-" * 80)
    print("Summary:")
    print("-" * 80)
    
    if has_text:
        print("✅ SUCCESS: Found raw text data!")
        print("   We can use this for XML-CNN training")
    else:
        print("❌ FAIL: Only TF-IDF features available, no raw text")
        print("   This is the same as what we already have")
        print()
        print("   The sklearn RCV1 dataset contains:")
        print("   - TF-IDF sparse feature vectors")
        print("   - Category labels")
        print("   - Feature names (vocabulary)")
        print("   - But NOT the original text documents")
    
    print()
    print("-" * 80)
    print("Data Download Location:")
    print("-" * 80)
    if hasattr(rcv1, 'data_home'):
        print(f"  {rcv1.data_home}")
    else:
        from sklearn.datasets._base import get_data_home
        print(f"  {get_data_home()}/rcv1")
    print()
    
    # Try to get split info
    print("-" * 80)
    print("Train/Test Split:")
    print("-" * 80)
    
    # Fetch train subset
    rcv1_train = fetch_rcv1(subset='train')
    rcv1_test = fetch_rcv1(subset='test')
    
    print(f"  Train samples: {rcv1_train.data.shape[0]:,}")
    print(f"  Test samples: {rcv1_test.data.shape[0]:,}")
    print(f"  Total samples: {rcv1_train.data.shape[0] + rcv1_test.data.shape[0]:,}")
    print(f"  Features: {rcv1_train.data.shape[1]:,}")
    print(f"  Categories: {rcv1_train.target.shape[1]}")
    print()
    
    print("-" * 80)
    print("Comparison with Paper:")
    print("-" * 80)
    print(f"  Paper reports (RCV1-v2):")
    print(f"    Train: 23,149")
    print(f"    Test:  781,265")
    print(f"    Labels: 103")
    print()
    print(f"  Sklearn RCV1:")
    print(f"    Train: {rcv1_train.data.shape[0]:,}")
    print(f"    Test:  {rcv1_test.data.shape[0]:,}")
    print(f"    Labels: {rcv1_train.target.shape[1]}")
    print()
    
    if rcv1_train.data.shape[0] == 23149 and rcv1_train.target.shape[1] == 103:
        print("  ✅ MATCH! This is the same dataset as the paper!")
    else:
        print("  ⚠️  Different from paper statistics")
    
    print()
    
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    import traceback
    traceback.print_exc()

print()
print("=" * 80)
print("EXPLORATION COMPLETE")
print("=" * 80)

