"""
Data loading and preprocessing utilities for XML-CNN
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import pickle
import os
from scipy.sparse import csr_matrix, load_npz


class TextDataset(Dataset):
    """
    Dataset for extreme multi-label text classification
    """
    
    def __init__(self, texts, labels, vocab, max_length=500):
        """
        Args:
            texts: List of text documents (strings or list of tokens)
            labels: Sparse matrix or dense array of labels (n_samples, n_labels)
            vocab: Vocabulary dictionary mapping words to indices
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        """
        Returns:
            text_indices: Tensor of word indices (max_length,)
            label_vector: Tensor of label indicators (num_labels,)
        """
        # Get text
        text = self.texts[idx]
        if isinstance(text, str):
            tokens = text.lower().split()
        else:
            tokens = text
        
        # Convert tokens to indices
        indices = [self.vocab.get(token, self.vocab.get('<UNK>', 1)) for token in tokens]
        
        # Truncate or pad
        if len(indices) > self.max_length:
            indices = indices[:self.max_length]
        else:
            indices = indices + [0] * (self.max_length - len(indices))
        
        text_tensor = torch.LongTensor(indices)
        
        # Get labels
        if isinstance(self.labels, csr_matrix):
            label_vector = self.labels[idx].toarray().flatten()
        else:
            label_vector = self.labels[idx]
        
        label_tensor = torch.FloatTensor(label_vector)
        
        return text_tensor, label_tensor


def build_vocabulary(texts, min_freq=5, max_vocab_size=None):
    """
    Build vocabulary from texts
    
    Args:
        texts: List of text documents
        min_freq: Minimum frequency for a word to be included
        max_vocab_size: Maximum vocabulary size
    
    Returns:
        vocab: Dictionary mapping words to indices
        word_freq: Counter of word frequencies
    """
    word_freq = Counter()
    
    for text in texts:
        if isinstance(text, str):
            tokens = text.lower().split()
        else:
            tokens = text
        word_freq.update(tokens)
    
    # Filter by frequency
    filtered_words = [word for word, freq in word_freq.items() if freq >= min_freq]
    
    # Sort by frequency (most common first)
    filtered_words = sorted(filtered_words, key=lambda w: word_freq[w], reverse=True)
    
    # Limit vocabulary size
    if max_vocab_size is not None:
        filtered_words = filtered_words[:max_vocab_size]
    
    # Build vocabulary (reserve 0 for padding, 1 for unknown)
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for idx, word in enumerate(filtered_words, start=2):
        vocab[word] = idx
    
    return vocab, word_freq


def load_dataset(data_dir, dataset_name, vocab=None, max_length=500):
    """
    Load dataset from directory
    
    Expected structure:
        data_dir/dataset_name/
            train_texts.txt (or train_texts.pkl)
            train_labels.npz (sparse matrix)
            test_texts.txt (or test_texts.pkl)
            test_labels.npz (sparse matrix)
    
    Args:
        data_dir: Root data directory
        dataset_name: Name of dataset
        vocab: Optional pre-built vocabulary
        max_length: Maximum sequence length
    
    Returns:
        train_dataset, test_dataset, vocab, num_labels
    """
    dataset_path = os.path.join(data_dir, dataset_name)
    
    # Load texts
    train_texts_path = os.path.join(dataset_path, 'train_texts.pkl')
    test_texts_path = os.path.join(dataset_path, 'test_texts.pkl')
    
    if os.path.exists(train_texts_path):
        with open(train_texts_path, 'rb') as f:
            train_texts = pickle.load(f)
    else:
        train_texts_path = os.path.join(dataset_path, 'train_texts.txt')
        with open(train_texts_path, 'r', encoding='utf-8') as f:
            train_texts = [line.strip() for line in f]
    
    if os.path.exists(test_texts_path):
        with open(test_texts_path, 'rb') as f:
            test_texts = pickle.load(f)
    else:
        test_texts_path = os.path.join(dataset_path, 'test_texts.txt')
        with open(test_texts_path, 'r', encoding='utf-8') as f:
            test_texts = [line.strip() for line in f]
    
    # Load labels (sparse matrices)
    train_labels = load_npz(os.path.join(dataset_path, 'train_labels.npz'))
    test_labels = load_npz(os.path.join(dataset_path, 'test_labels.npz'))
    
    num_labels = train_labels.shape[1]
    
    # Build vocabulary if not provided
    if vocab is None:
        print("Building vocabulary...")
        vocab, _ = build_vocabulary(train_texts, min_freq=5)
        print(f"Vocabulary size: {len(vocab)}")
        
        # Save vocabulary
        vocab_path = os.path.join(dataset_path, 'vocab.pkl')
        with open(vocab_path, 'wb') as f:
            pickle.dump(vocab, f)
    
    # Create datasets
    train_dataset = TextDataset(train_texts, train_labels, vocab, max_length)
    test_dataset = TextDataset(test_texts, test_labels, vocab, max_length)
    
    return train_dataset, test_dataset, vocab, num_labels


def create_data_loaders(train_dataset, test_dataset, batch_size=32, num_workers=4):
    """
    Create data loaders for training and testing
    
    Args:
        train_dataset: Training dataset
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of workers for data loading
    
    Returns:
        train_loader, test_loader
    """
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
    
    return train_loader, test_loader


def load_pretrained_embeddings(vocab, embedding_path, embedding_dim=300):
    """
    Load pretrained word embeddings (e.g., Word2Vec, GloVe)
    
    Args:
        vocab: Vocabulary dictionary
        embedding_path: Path to pretrained embeddings
        embedding_dim: Dimension of embeddings
    
    Returns:
        embedding_matrix: Numpy array of shape (vocab_size, embedding_dim)
    """
    from gensim.models import KeyedVectors
    
    print(f"Loading pretrained embeddings from {embedding_path}...")
    
    # Load pretrained embeddings
    if embedding_path.endswith('.bin'):
        pretrained = KeyedVectors.load_word2vec_format(embedding_path, binary=True)
    else:
        pretrained = KeyedVectors.load_word2vec_format(embedding_path, binary=False)
    
    # Initialize embedding matrix
    vocab_size = len(vocab)
    embedding_matrix = np.random.uniform(-0.1, 0.1, (vocab_size, embedding_dim))
    
    # Fill in embeddings for words in vocabulary
    found = 0
    for word, idx in vocab.items():
        if word in pretrained:
            embedding_matrix[idx] = pretrained[word]
            found += 1
    
    print(f"Found embeddings for {found}/{vocab_size} words ({100*found/vocab_size:.2f}%)")
    
    return embedding_matrix


