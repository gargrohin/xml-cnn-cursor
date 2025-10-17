"""
Data loader for AmazonCat-13K dataset (JSON format with raw text)
"""
import gzip
import json
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
from tqdm import tqdm
import os


def load_amazon_json(filepath):
    """
    Load Amazon dataset from gzipped JSON file
    
    Args:
        filepath: Path to .json.gz file
        
    Returns:
        List of dictionaries with keys: uid, title, content, target_ind, target_rel
    """
    print(f"Loading {filepath}...")
    samples = []
    
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading samples"):
            sample = json.loads(line)
            samples.append(sample)
    
    return samples


def build_vocabulary(samples, max_vocab_size=50000, min_freq=2):
    """
    Build vocabulary from text data
    
    Args:
        samples: List of sample dictionaries
        max_vocab_size: Maximum vocabulary size
        min_freq: Minimum word frequency to include
        
    Returns:
        vocab: Dictionary mapping word to index
        word_freq: Counter of word frequencies
    """
    print("Building vocabulary...")
    word_freq = Counter()
    
    for sample in tqdm(samples, desc="Counting words"):
        # Combine title and content
        text = (sample['title'] + ' ' + sample['content']).lower()
        words = text.split()
        word_freq.update(words)
    
    print(f"Total unique words: {len(word_freq):,}")
    print(f"Total word occurrences: {sum(word_freq.values()):,}")
    
    # Filter by frequency and limit size
    filtered_words = [
        word for word, freq in word_freq.most_common()
        if freq >= min_freq
    ][:max_vocab_size]
    
    # Create vocabulary (reserve 0 for padding, 1 for unknown)
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word in filtered_words:
        vocab[word] = len(vocab)
    
    print(f"Final vocabulary size: {len(vocab):,}")
    print(f"Removed {len(word_freq) - len(vocab):,} rare/excess words")
    
    return vocab, word_freq


def load_word2vec_embeddings(vocab, embedding_path, embedding_dim=300):
    """
    Load pre-trained Word2Vec embeddings for vocabulary
    
    Args:
        vocab: Vocabulary dictionary (word -> index)
        embedding_path: Path to Word2Vec binary file
        embedding_dim: Dimension of embeddings (default: 300)
        
    Returns:
        embedding_matrix: Numpy array of shape (vocab_size, embedding_dim)
    """
    from gensim.models import KeyedVectors
    
    import time
    
    print(f"\n📥 Loading Word2Vec embeddings from {embedding_path}...")
    print("   This may take 2-3 minutes for the first load (1.6GB file)...")
    print("   Status: Checking file exists...", flush=True)
    
    # Load pre-trained embeddings
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(
            f"Word2Vec file not found: {embedding_path}\n"
            f"Please download GoogleNews-vectors-negative300.bin.gz from:\n"
            f"https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit?usp=sharing"
        )
    
    print("   Status: Reading and decompressing file...", flush=True)
    # Load pretrained embeddings (handles .bin and .bin.gz)
    start_time = time.time()
    word2vec = KeyedVectors.load_word2vec_format(embedding_path, binary=True)
    load_time = time.time() - start_time
    print(f"   ✓ Loaded {len(word2vec):,} pre-trained vectors in {load_time:.1f}s", flush=True)
    
    # Initialize embedding matrix with random values (for OOV words)
    print(f"\n🔧 Building embedding matrix for vocabulary...", flush=True)
    print(f"   Vocab size: {len(vocab):,} words")
    print(f"   Embedding dim: {embedding_dim}")
    print(f"   Status: Initializing random embeddings...", flush=True)
    
    vocab_size = len(vocab)
    embedding_matrix = np.random.uniform(-0.1, 0.1, (vocab_size, embedding_dim)).astype(np.float32)
    
    # Set padding vector to zeros
    embedding_matrix[vocab['<PAD>']] = np.zeros(embedding_dim)
    
    # Fill in embeddings for words in vocabulary
    print(f"   Status: Matching vocabulary words with Word2Vec...", flush=True)
    found = 0
    for word, idx in vocab.items():
        if word in word2vec:
            embedding_matrix[idx] = word2vec[word]
            found += 1
    
    coverage = 100.0 * found / vocab_size
    print(f"   ✓ Coverage: {found:,}/{vocab_size:,} words found in Word2Vec ({coverage:.2f}%)")
    print(f"   ✓ OOV words: {vocab_size - found:,} (using random initialization)")
    print(f"\n✅ Pre-trained Word2Vec embeddings ready!\n", flush=True)
    
    return embedding_matrix


def tokenize_text(text, vocab, max_length=500):
    """
    Tokenize and encode text
    
    Args:
        text: String to tokenize
        vocab: Vocabulary dictionary
        max_length: Maximum sequence length
        
    Returns:
        List of token indices
    """
    words = text.lower().split()
    tokens = [vocab.get(word, vocab['<UNK>']) for word in words]
    
    # Truncate or pad
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    else:
        tokens = tokens + [vocab['<PAD>']] * (max_length - len(tokens))
    
    return tokens


class AmazonDataset(Dataset):
    """
    PyTorch Dataset for Amazon text classification
    """
    def __init__(self, samples, vocab, num_labels, max_length=500):
        """
        Args:
            samples: List of sample dictionaries
            vocab: Vocabulary dictionary
            num_labels: Total number of labels
            max_length: Maximum sequence length
        """
        self.samples = samples
        self.vocab = vocab
        self.num_labels = num_labels
        self.max_length = max_length
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Combine title and content
        text = sample['title'] + ' ' + sample['content']
        
        # Tokenize
        tokens = tokenize_text(text, self.vocab, self.max_length)
        
        # Create label vector
        labels = np.zeros(self.num_labels, dtype=np.float32)
        for label_idx in sample['target_ind']:
            if label_idx < self.num_labels:
                labels[label_idx] = 1.0
        
        return torch.LongTensor(tokens), torch.FloatTensor(labels)


def load_amazon_dataset(data_dir, max_vocab_size=50000, min_freq=2, max_length=500):
    """
    Load complete Amazon dataset
    
    Args:
        data_dir: Directory containing trn.json.gz and tst.json.gz
        max_vocab_size: Maximum vocabulary size
        min_freq: Minimum word frequency
        max_length: Maximum sequence length
        
    Returns:
        train_dataset: Training Dataset
        test_dataset: Test Dataset
        vocab: Vocabulary dictionary
        num_labels: Number of labels
    """
    # Load raw data - check for both naming patterns
    # Amazon-13K uses: trn.json.gz, tst.json.gz
    # Amazon-670K uses: trn.raw.json.gz, tst.raw.json.gz
    train_path = os.path.join(data_dir, 'trn.json.gz')
    if not os.path.exists(train_path):
        train_path = os.path.join(data_dir, 'trn.raw.json.gz')
    
    test_path = os.path.join(data_dir, 'tst.json.gz')
    if not os.path.exists(test_path):
        test_path = os.path.join(data_dir, 'tst.raw.json.gz')
    
    train_samples = load_amazon_json(train_path)
    test_samples = load_amazon_json(test_path)
    
    print(f"Loaded {len(train_samples):,} training samples")
    print(f"Loaded {len(test_samples):,} test samples")
    
    # Build vocabulary from training data
    vocab, word_freq = build_vocabulary(
        train_samples,
        max_vocab_size=max_vocab_size,
        min_freq=min_freq
    )
    
    # Get number of labels
    num_labels = max(
        max(s['target_ind']) for s in train_samples + test_samples
    ) + 1
    print(f"Number of labels: {num_labels}")
    
    # Create datasets
    train_dataset = AmazonDataset(train_samples, vocab, num_labels, max_length)
    test_dataset = AmazonDataset(test_samples, vocab, num_labels, max_length)
    
    # Compute statistics
    train_labels_per_sample = np.mean([len(s['target_ind']) for s in train_samples])
    test_labels_per_sample = np.mean([len(s['target_ind']) for s in test_samples])
    train_text_length = np.mean([
        len((s['title'] + ' ' + s['content']).split()) for s in train_samples
    ])
    test_text_length = np.mean([
        len((s['title'] + ' ' + s['content']).split()) for s in test_samples
    ])
    
    print(f"\nDataset Statistics:")
    print(f"  Avg labels per sample (train): {train_labels_per_sample:.2f}")
    print(f"  Avg labels per sample (test):  {test_labels_per_sample:.2f}")
    print(f"  Avg text length (train):        {train_text_length:.0f} words")
    print(f"  Avg text length (test):         {test_text_length:.0f} words")
    print(f"  Vocabulary coverage:            {len(vocab):,} / {len(word_freq):,}")
    
    return train_dataset, test_dataset, vocab, num_labels


def create_amazon_dataloaders(train_dataset, test_dataset, batch_size=32, num_workers=4):
    """
    Create PyTorch DataLoaders
    
    Args:
        train_dataset: Training Dataset
        test_dataset: Test Dataset
        batch_size: Batch size
        num_workers: Number of worker processes
        
    Returns:
        train_loader: Training DataLoader
        test_loader: Test DataLoader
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


if __name__ == '__main__':
    # Test the data loader
    print("=" * 80)
    print("TESTING AMAZON DATA LOADER")
    print("=" * 80)
    print()
    
    data_dir = 'data/AmazonCat-13K.raw'
    
    # Load dataset
    train_dataset, test_dataset, vocab, num_labels = load_amazon_dataset(
        data_dir,
        max_vocab_size=50000,
        min_freq=2,
        max_length=500
    )
    
    print()
    print("=" * 80)
    print("TESTING DATALOADER")
    print("=" * 80)
    
    # Create dataloaders
    train_loader, test_loader = create_amazon_dataloaders(
        train_dataset,
        test_dataset,
        batch_size=32
    )
    
    # Test one batch
    print(f"\nTesting batch loading...")
    for texts, labels in train_loader:
        print(f"  Text batch shape: {texts.shape}")
        print(f"  Label batch shape: {labels.shape}")
        print(f"  Labels per sample: {labels.sum(dim=1).mean():.2f}")
        break
    
    print()
    print("✅ Data loader test complete!")

