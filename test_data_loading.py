"""
Test script to verify RCV1 data loading
This will show us exactly what we're working with
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("="*80)
print("RCV1 DATA LOADING TEST")
print("="*80)

# Test 1: Check file format with manual parsing
print("\n[TEST 1] Manual file format inspection")
print("-"*80)

train_file = '/Users/rohin.garg/Documents/cursor_xml-cnn/data/RCV1/rcv1x_train.txt'

with open(train_file, 'r') as f:
    # Read header
    header = f.readline().strip()
    print(f"Header: {header}")
    parts = header.split()
    num_samples, num_features, num_labels = int(parts[0]), int(parts[1]), int(parts[2])
    print(f"  -> {num_samples:,} samples")
    print(f"  -> {num_features:,} features") 
    print(f"  -> {num_labels:,} labels")
    
    # Read first sample
    print("\nFirst training sample:")
    line = f.readline().strip()
    parts = line.split()
    
    # Labels are first (comma-separated)
    label_part = parts[0]
    labels = [int(l) for l in label_part.split(',')]
    print(f"  Labels ({len(labels)}): {labels}")
    
    # Features are rest (index:value)
    feature_count = len(parts) - 1
    print(f"  Features: {feature_count} non-zero features")
    print(f"  First 5 features: {parts[1:6]}")
    
    # Parse one feature
    feat_idx, feat_val = parts[1].split(':')
    print(f"  Example: feature {feat_idx} = {feat_val}")

print("\n[TEST 2] Loading with sklearn")
print("-"*80)

from sklearn.datasets import load_svmlight_file
import numpy as np

print("Loading training data (this may take 1-2 minutes)...")
start_time = time.time()

with open(train_file, 'rb') as f:
    # Read header
    header = f.readline().decode('utf-8').strip()
    num_samples, num_features, num_labels = [int(x) for x in header.split()]
    print(f"Expected shape: ({num_samples}, {num_features})")
    
    # Load with sklearn
    try:
        features, labels = load_svmlight_file(
            f, 
            n_features=num_features,
            multilabel=True,
            zero_based=True
        )
        
        load_time = time.time() - start_time
        print(f"✓ Loaded in {load_time:.2f} seconds")
        print(f"Features shape: {features.shape}")
        print(f"Features type: {type(features)}")
        print(f"Features dtype: {features.dtype}")
        print(f"Features nnz: {features.nnz:,}")
        print(f"Features sparsity: {1 - (features.nnz / (features.shape[0] * features.shape[1])):.4f}")
        print(f"Labels: {len(labels)} samples")
        print(f"First sample labels: {labels[0]}")
        print(f"First sample #labels: {len(labels[0])}")
        
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        import traceback
        traceback.print_exc()

print("\n[TEST 3] Converting labels to sparse matrix")
print("-"*80)

from scipy.sparse import csr_matrix

def labels_to_sparse(labels_list, num_labels):
    """Convert list of label lists to sparse matrix"""
    rows, cols, data = [], [], []
    for i, sample_labels in enumerate(labels_list):
        for label in sample_labels:
            rows.append(i)
            cols.append(int(label))
            data.append(1.0)
    
    return csr_matrix((data, (rows, cols)), shape=(len(labels_list), num_labels))

try:
    print("Converting labels...")
    start_time = time.time()
    labels_sparse = labels_to_sparse(labels, num_labels)
    convert_time = time.time() - start_time
    
    print(f"✓ Converted in {convert_time:.2f} seconds")
    print(f"Labels shape: {labels_sparse.shape}")
    print(f"Labels nnz: {labels_sparse.nnz:,}")
    print(f"Avg labels per sample: {labels_sparse.nnz / labels_sparse.shape[0]:.2f}")
    
    # Check label distribution
    label_counts = np.array(labels_sparse.sum(axis=0)).flatten()
    print(f"\nLabel distribution:")
    print(f"  Min samples per label: {label_counts.min():.0f}")
    print(f"  Max samples per label: {label_counts.max():.0f}")
    print(f"  Avg samples per label: {label_counts.mean():.2f}")
    print(f"  Median samples per label: {np.median(label_counts):.0f}")
    
except Exception as e:
    print(f"✗ Error converting labels: {e}")
    import traceback
    traceback.print_exc()

print("\n[TEST 4] Testing our data loader")
print("-"*80)

try:
    from data_loader_bow import read_sparse_data, get_feature_statistics
    
    print("Using our custom data loader...")
    start_time = time.time()
    
    features, labels, ns, nf, nl = read_sparse_data(
        train_file, header=True, dtype='float32', zero_based=True
    )
    
    load_time = time.time() - start_time
    print(f"✓ Loaded in {load_time:.2f} seconds")
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # Get statistics
    feat_stats = get_feature_statistics(features)
    label_stats = get_feature_statistics(labels)
    
    print(f"\nFeature statistics:")
    for key, val in feat_stats.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val:,}")
    
    print(f"\nLabel statistics:")
    print(f"  Avg labels per sample: {label_stats['avg_nnz_per_sample']:.2f}")
    
except Exception as e:
    print(f"✗ Error with custom loader: {e}")
    import traceback
    traceback.print_exc()

print("\n[TEST 5] Creating PyTorch DataLoader")
print("-"*80)

try:
    import torch
    from data_loader_bow import BOWDataset
    from torch.utils.data import DataLoader as TorchDataLoader
    
    print("Creating PyTorch dataset...")
    dataset = BOWDataset(features, labels, max_features=None)
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Features per sample: {dataset.num_features:,}")
    print(f"Labels per sample: {dataset.num_labels:,}")
    
    # Test getting one sample
    print("\nTesting __getitem__...")
    sample_feat, sample_label = dataset[0]
    print(f"  Features shape: {sample_feat.shape}")
    print(f"  Features type: {type(sample_feat)}")
    print(f"  Labels shape: {sample_label.shape}")
    print(f"  Labels type: {type(sample_label)}")
    print(f"  Labels sum: {sample_label.sum().item():.0f}")
    
    # Create dataloader
    print("\nCreating DataLoader...")
    dataloader = TorchDataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0  # Use 0 for testing
    )
    
    print(f"DataLoader created with {len(dataloader)} batches")
    
    # Test one batch
    print("\nTesting one batch...")
    batch_feat, batch_label = next(iter(dataloader))
    print(f"  Batch features shape: {batch_feat.shape}")
    print(f"  Batch labels shape: {batch_label.shape}")
    print(f"  Avg labels per sample in batch: {batch_label.sum(dim=1).mean().item():.2f}")
    
    print("✓ DataLoader working!")
    
except Exception as e:
    print(f"✗ Error with PyTorch DataLoader: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("DATA LOADING TEST COMPLETE")
print("="*80)

