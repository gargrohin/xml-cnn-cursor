"""
Preprocess raw dataset files into format required by XML-CNN

This script converts raw text and label files from the Extreme Classification
Repository into the format expected by our data loader.
"""

import argparse
import os
import pickle
import numpy as np
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.datasets import load_svmlight_file
from tqdm import tqdm


def load_libsvm_format(file_path, n_features=None):
    """
    Load data in LIBSVM format
    
    Args:
        file_path: Path to LIBSVM format file
        n_features: Number of features (if known)
    
    Returns:
        X: Feature matrix (sparse)
        y: Label matrix (sparse)
    """
    print(f"Loading {file_path}...")
    
    # LIBSVM format for multi-label: label1,label2,... feature1:value1 feature2:value2 ...
    X_data = []
    y_data = []
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    for line in tqdm(lines, desc="Parsing"):
        parts = line.strip().split(' ', 1)
        
        # Parse labels
        labels = [int(l) for l in parts[0].split(',') if l]
        y_data.append(labels)
        
        # Parse features
        if len(parts) > 1:
            features = {}
            for item in parts[1].split():
                if ':' in item:
                    idx, val = item.split(':')
                    features[int(idx)] = float(val)
            X_data.append(features)
        else:
            X_data.append({})
    
    # Convert to sparse matrices
    n_samples = len(X_data)
    
    # Determine number of features
    if n_features is None:
        n_features = max(max(f.keys()) if f else 0 for f in X_data) + 1
    
    # Build X matrix
    X_row, X_col, X_val = [], [], []
    for i, features in enumerate(X_data):
        for j, v in features.items():
            X_row.append(i)
            X_col.append(j)
            X_val.append(v)
    
    X = csr_matrix((X_val, (X_row, X_col)), shape=(n_samples, n_features))
    
    # Build y matrix (determine number of labels)
    n_labels = max(max(labels) if labels else 0 for labels in y_data) + 1
    
    y_row, y_col = [], []
    for i, labels in enumerate(y_data):
        for j in labels:
            y_row.append(i)
            y_col.append(j)
    
    y = csr_matrix((np.ones(len(y_row)), (y_row, y_col)), 
                   shape=(n_samples, n_labels))
    
    return X, y


def load_text_file(file_path):
    """
    Load raw text documents
    
    Args:
        file_path: Path to text file (one document per line)
    
    Returns:
        List of text documents
    """
    print(f"Loading {file_path}...")
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        texts = [line.strip() for line in f]
    return texts


def preprocess_dataset(
    data_dir,
    dataset_name,
    train_text_file=None,
    train_label_file=None,
    test_text_file=None,
    test_label_file=None
):
    """
    Preprocess a dataset
    
    Args:
        data_dir: Root data directory
        dataset_name: Name of dataset
        train_text_file: Path to training text file
        train_label_file: Path to training label file
        test_text_file: Path to test text file
        test_label_file: Path to test label file
    """
    dataset_dir = os.path.join(data_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Preprocessing {dataset_name}")
    print(f"{'='*60}\n")
    
    # Load training data
    if train_text_file:
        train_texts = load_text_file(train_text_file)
        with open(os.path.join(dataset_dir, 'train_texts.pkl'), 'wb') as f:
            pickle.dump(train_texts, f)
        print(f"Saved {len(train_texts)} training texts")
    
    if train_label_file:
        _, train_labels = load_libsvm_format(train_label_file)
        save_npz(os.path.join(dataset_dir, 'train_labels.npz'), train_labels)
        print(f"Saved training labels: {train_labels.shape}")
    
    # Load test data
    if test_text_file:
        test_texts = load_text_file(test_text_file)
        with open(os.path.join(dataset_dir, 'test_texts.pkl'), 'wb') as f:
            pickle.dump(test_texts, f)
        print(f"Saved {len(test_texts)} test texts")
    
    if test_label_file:
        _, test_labels = load_libsvm_format(test_label_file)
        save_npz(os.path.join(dataset_dir, 'test_labels.npz'), test_labels)
        print(f"Saved test labels: {test_labels.shape}")
    
    print(f"\n✓ Dataset {dataset_name} preprocessed successfully!")
    print(f"Output directory: {dataset_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess datasets for XML-CNN'
    )
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Root data directory')
    parser.add_argument('--train_text', type=str,
                        help='Path to training text file')
    parser.add_argument('--train_labels', type=str,
                        help='Path to training labels file')
    parser.add_argument('--test_text', type=str,
                        help='Path to test text file')
    parser.add_argument('--test_labels', type=str,
                        help='Path to test labels file')
    
    args = parser.parse_args()
    
    preprocess_dataset(
        args.data_dir,
        args.dataset,
        args.train_text,
        args.train_labels,
        args.test_text,
        args.test_labels
    )


if __name__ == '__main__':
    main()


