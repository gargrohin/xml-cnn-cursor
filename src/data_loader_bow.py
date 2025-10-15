"""
Data loader for XML-CNN using bag-of-words features
Adapts bag-of-words sparse features for use with XML-CNN architecture
"""
import sys
import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.sparse import csr_matrix
from sklearn.datasets import load_svmlight_file


def _ll_to_sparse(ll_labels, shape=None, dtype='float32'):
    """
    Convert list of lists to sparse matrix
    """
    rows, cols, data = [], [], []
    for i, labels in enumerate(ll_labels):
        if isinstance(labels, (list, tuple, np.ndarray)):
            for label in labels:
                rows.append(i)
                cols.append(int(label))
                data.append(1.0)
    
    if shape is None:
        num_rows = len(ll_labels)
        num_cols = max(cols) + 1 if cols else 0
        shape = (num_rows, num_cols)
    
    return csr_matrix((data, (rows, cols)), shape=shape, dtype=dtype)


def read_sparse_data(filename, header=True, dtype='float32', zero_based=True):
    """
    Read data in libsvm format with multi-label support
    Format: num_samples num_features num_labels
    Then each line: label1,label2,... feat_idx:val feat_idx:val ...
    
    Args:
        filename: str - path to file
        header: bool - whether file has header
        dtype: str - data type for values
        zero_based: bool - whether indices are zero-based
    
    Returns:
        features: csr_matrix - shape (num_samples, num_features)
        labels: csr_matrix - shape (num_samples, num_labels)
        num_samples, num_features, num_labels: ints
    """
    with open(filename, 'rb') as f:
        _l_shape = None
        num_samples, num_features, num_labels = None, None, None
        
        if header:
            line = f.readline().decode('utf-8').rstrip("\n")
            parts = line.split()
            num_samples = int(parts[0])
            num_features = int(parts[1])
            num_labels = int(parts[2])
            _l_shape = (num_samples, num_labels)
            print(f"Header: {num_samples} samples, {num_features} features, {num_labels} labels")
        
        # Load features and labels using sklearn's load_svmlight_file
        features, labels = load_svmlight_file(
            f, 
            n_features=num_features, 
            multilabel=True, 
            zero_based=zero_based
        )
        
        # Convert labels from list of lists to sparse matrix
        labels = _ll_to_sparse(labels, shape=_l_shape, dtype=dtype)
        
    return features, labels, num_samples, num_features, num_labels


class BOWDataset(Dataset):
    """
    PyTorch Dataset for bag-of-words features
    Converts sparse BOW features to dense tensors for CNN processing
    """
    def __init__(self, features, labels, max_features=None):
        """
        Args:
            features: scipy sparse matrix (num_samples, num_features)
            labels: scipy sparse matrix (num_samples, num_labels)
            max_features: int, optional - limit vocabulary size
        """
        self.features = features
        self.labels = labels
        self.num_samples = features.shape[0]
        self.num_features = features.shape[1]
        self.num_labels = labels.shape[1]
        
        if max_features and max_features < self.num_features:
            self.num_features = max_features
            # Keep only top features (can be refined later)
            self.features = self.features[:, :max_features]
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        Returns:
            features: torch.FloatTensor of shape (num_features,)
            labels: torch.FloatTensor of shape (num_labels,)
        """
        # Get sparse row and convert to dense
        feat_row = self.features[idx].toarray().flatten()
        label_row = self.labels[idx].toarray().flatten()
        
        return (
            torch.FloatTensor(feat_row),
            torch.FloatTensor(label_row)
        )


class BOWSequenceDataset(Dataset):
    """
    PyTorch Dataset that converts BOW to sequence representation
    Creates a pseudo-sequence from BOW by repeating word indices
    proportional to their frequency (for CNN processing)
    """
    def __init__(self, features, labels, max_length=500, max_features=None):
        """
        Args:
            features: scipy sparse matrix (num_samples, num_features) - BOW
            labels: scipy sparse matrix (num_samples, num_labels)
            max_length: int - maximum sequence length
            max_features: int, optional - vocabulary size limit
        """
        self.features = features.tocsr()  # Ensure CSR format
        self.labels = labels.tocsr()
        self.num_samples = features.shape[0]
        self.num_features = features.shape[1]
        self.num_labels = labels.shape[1]
        self.max_length = max_length
        
        if max_features and max_features < self.num_features:
            self.num_features = max_features
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        Returns:
            sequence: torch.LongTensor of shape (max_length,) - word indices
            labels: torch.FloatTensor of shape (num_labels,)
        """
        # Get sparse row
        feat_row = self.features[idx]
        label_row = self.labels[idx].toarray().flatten()
        
        # Get non-zero indices and their values (word frequencies)
        indices = feat_row.indices
        values = feat_row.data
        
        # Create sequence by repeating words based on their frequency
        sequence = []
        for word_idx, freq in zip(indices, values):
            if word_idx < self.num_features:  # Respect vocab limit
                # Add word index, repeated proportional to frequency
                # Use int(freq) or scale it appropriately
                count = max(1, int(freq * 10))  # Scale factor
                sequence.extend([word_idx] * count)
        
        # Truncate or pad to max_length
        if len(sequence) > self.max_length:
            # Random sample to preserve diversity
            indices = np.random.choice(len(sequence), self.max_length, replace=False)
            sequence = [sequence[i] for i in sorted(indices)]
        else:
            # Pad with zeros (padding index)
            sequence = sequence + [0] * (self.max_length - len(sequence))
        
        return (
            torch.LongTensor(sequence),
            torch.FloatTensor(label_row)
        )


def load_bow_data(data_dir, train_file, test_file):
    """
    Load bag-of-words data
    
    Args:
        data_dir: str - directory containing data files
        train_file: str - training file name (e.g., 'rcv1x_train.txt')
        test_file: str - test file name (e.g., 'rcv1x_test.txt')
    
    Returns:
        train_features: scipy sparse matrix
        train_labels: scipy sparse matrix  
        test_features: scipy sparse matrix
        test_labels: scipy sparse matrix
        num_features: int
        num_labels: int
    """
    train_path = os.path.join(data_dir, train_file)
    test_path = os.path.join(data_dir, test_file)
    
    print(f"Loading training data from {train_path}...")
    train_features, train_labels, num_train, num_feat_train, num_labels_train = \
        read_sparse_data(train_path, header=True, dtype='float32', zero_based=True)
    
    print(f"Loading test data from {test_path}...")
    test_features, test_labels, num_test, num_feat_test, num_labels_test = \
        read_sparse_data(test_path, header=True, dtype='float32', zero_based=True)
    
    num_features = max(num_feat_train, num_feat_test)
    num_labels = max(num_labels_train, num_labels_test)
    
    print(f"Data loaded successfully!")
    print(f"  Train: {num_train} samples, {num_feat_train} features, {num_labels_train} labels")
    print(f"  Test: {num_test} samples, {num_feat_test} features, {num_labels_test} labels")
    
    return train_features, train_labels, test_features, test_labels, num_features, num_labels


def create_bow_dataloaders(train_features, train_labels, test_features, test_labels,
                            batch_size=32, max_length=500, max_features=None,
                            use_sequence=True, num_workers=4):
    """
    Create PyTorch DataLoaders for BOW data
    
    Args:
        train_features: scipy sparse matrix
        train_labels: scipy sparse matrix
        test_features: scipy sparse matrix
        test_labels: scipy sparse matrix
        batch_size: int
        max_length: int - for sequence representation
        max_features: int, optional - vocabulary size limit
        use_sequence: bool - if True, use sequence representation; else use dense BOW
        num_workers: int - number of data loading workers
    
    Returns:
        train_loader: DataLoader
        test_loader: DataLoader
        dataset_info: dict with metadata
    """
    if use_sequence:
        train_dataset = BOWSequenceDataset(
            train_features, train_labels, max_length=max_length, max_features=max_features
        )
        test_dataset = BOWSequenceDataset(
            test_features, test_labels, max_length=max_length, max_features=max_features
        )
    else:
        train_dataset = BOWDataset(
            train_features, train_labels, max_features=max_features
        )
        test_dataset = BOWDataset(
            test_features, test_labels, max_features=max_features
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    dataset_info = {
        'num_train': train_dataset.num_samples,
        'num_test': test_dataset.num_samples,
        'num_features': train_dataset.num_features,
        'num_labels': train_dataset.num_labels,
        'max_length': max_length if use_sequence else None,
    }
    
    return train_loader, test_loader, dataset_info


def get_feature_statistics(features):
    """
    Get statistics about the BOW features
    
    Args:
        features: scipy sparse matrix
    
    Returns:
        dict with statistics
    """
    num_samples, num_features = features.shape
    nnz = features.nnz
    
    # Average non-zeros per sample
    avg_nnz = nnz / num_samples
    
    # Sparsity
    total_elements = num_samples * num_features
    sparsity = 1 - (nnz / total_elements)
    
    # Feature frequency
    feat_freq = np.array(features.sum(axis=0)).flatten()
    
    stats = {
        'num_samples': num_samples,
        'num_features': num_features,
        'total_nnz': nnz,
        'avg_nnz_per_sample': avg_nnz,
        'sparsity': sparsity,
        'min_feature_freq': feat_freq.min(),
        'max_feature_freq': feat_freq.max(),
        'avg_feature_freq': feat_freq.mean(),
    }
    
    return stats


if __name__ == '__main__':
    # Test loading RCV1 dataset
    data_dir = '/Users/rohin.garg/Documents/cursor_xml-cnn/data/RCV1'
    
    train_features, train_labels, test_features, test_labels, num_features, num_labels = \
        load_bow_data(data_dir, 'rcv1x_train.txt', 'rcv1x_test.txt')
    
    print("\n" + "="*60)
    print("Training Data Statistics:")
    print("="*60)
    train_stats = get_feature_statistics(train_features)
    for key, value in train_stats.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    print("Test Data Statistics:")
    print("="*60)
    test_stats = get_feature_statistics(test_features)
    for key, value in test_stats.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    print("Label Statistics:")
    print("="*60)
    train_label_stats = get_feature_statistics(train_labels)
    print(f"  Training labels per sample (avg): {train_label_stats['avg_nnz_per_sample']:.2f}")
    test_label_stats = get_feature_statistics(test_labels)
    print(f"  Test labels per sample (avg): {test_label_stats['avg_nnz_per_sample']:.2f}")
    
    # Create dataloaders
    print("\n" + "="*60)
    print("Creating DataLoaders...")
    print("="*60)
    
    train_loader, test_loader, dataset_info = create_bow_dataloaders(
        train_features, train_labels, test_features, test_labels,
        batch_size=32, max_length=500, max_features=30000, use_sequence=True
    )
    
    print("Dataset Info:")
    for key, value in dataset_info.items():
        print(f"  {key}: {value}")
    
    # Test a batch
    print("\n" + "="*60)
    print("Testing DataLoader...")
    print("="*60)
    
    for batch_idx, (features, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  Features shape: {features.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Labels nnz (avg): {labels.sum(dim=1).mean().item():.2f}")
        if batch_idx >= 2:
            break
    
    print("\nData loading test completed successfully!")

