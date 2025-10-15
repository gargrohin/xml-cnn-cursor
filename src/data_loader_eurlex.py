"""
Data loader for EUR-Lex Multi-label Classification Dataset from HuggingFace
Source: coastalcph/multi_eurlex
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from collections import Counter
from tqdm import tqdm
import re


class EURLexDataset(Dataset):
    """PyTorch Dataset for EUR-Lex documents"""
    
    def __init__(self, hf_dataset, vocab, max_length, label_map):
        """
        Args:
            hf_dataset: HuggingFace dataset split (train/val/test)
            vocab: Dictionary mapping words to indices
            max_length: Maximum sequence length
            label_map: Dictionary mapping label IDs to indices
        """
        self.hf_dataset = hf_dataset
        self.vocab = vocab
        self.max_length = max_length
        self.label_map = label_map
        self.num_labels = len(label_map)
    
    def __len__(self):
        return len(self.hf_dataset)
    
    def __getitem__(self, idx):
        sample = self.hf_dataset[idx]
        
        # Get text and labels
        text = sample['text']
        label_ids = sample['labels']
        
        # Tokenize text
        tokens = self.tokenize(text)
        
        # Convert to IDs
        input_ids = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]
        
        # Pad or truncate
        if len(input_ids) < self.max_length:
            input_ids += [self.vocab['<pad>']] * (self.max_length - len(input_ids))
        else:
            input_ids = input_ids[:self.max_length]
        
        # Create label vector
        label_vector = torch.zeros(self.num_labels, dtype=torch.float)
        for label_id in label_ids:
            if label_id in self.label_map:
                label_vector[self.label_map[label_id]] = 1.0
        
        return torch.tensor(input_ids, dtype=torch.long), label_vector
    
    @staticmethod
    def tokenize(text):
        """Simple tokenization: lowercase and split by whitespace"""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove punctuation
        return text.split()


def load_eurlex_data(
    max_length=500,
    vocab_size=50000,
    min_freq=5,
    subset_size=None,
    trust_remote_code=True
):
    """
    Load EUR-Lex dataset from HuggingFace
    
    Args:
        max_length: Maximum sequence length for padding/truncation
        vocab_size: Maximum vocabulary size
        min_freq: Minimum word frequency to include in vocabulary
        subset_size: If not None, use only first N samples from each split (for testing)
        trust_remote_code: Required for loading this dataset
    
    Returns:
        train_dataset: Training PyTorch dataset
        val_dataset: Validation PyTorch dataset
        test_dataset: Test PyTorch dataset
        vocab: Vocabulary dictionary
        num_labels: Number of unique labels
        label_names: List of label indices (not names, as dataset doesn't provide them)
    """
    
    print("=" * 80)
    print("LOADING EUR-LEX DATASET")
    print("=" * 80)
    print()
    
    # Load HuggingFace dataset
    print("Loading from HuggingFace (this may take a few minutes)...")
    hf_dataset = load_dataset('coastalcph/multi_eurlex', 'en', trust_remote_code=trust_remote_code)
    
    print("✓ Dataset loaded!")
    print()
    
    # Apply subset if requested
    if subset_size:
        print(f"Using subset of {subset_size} samples per split for testing")
        hf_dataset['train'] = hf_dataset['train'].select(range(min(subset_size, len(hf_dataset['train']))))
        hf_dataset['validation'] = hf_dataset['validation'].select(range(min(subset_size, len(hf_dataset['validation']))))
        hf_dataset['test'] = hf_dataset['test'].select(range(min(subset_size, len(hf_dataset['test']))))
        print()
    
    print(f"Splits:")
    print(f"  Train: {len(hf_dataset['train']):,} samples")
    print(f"  Validation: {len(hf_dataset['validation']):,} samples")
    print(f"  Test: {len(hf_dataset['test']):,} samples")
    print()
    
    # Build vocabulary from training set
    print("Building vocabulary from training set...")
    word_counts = Counter()
    
    for sample in tqdm(hf_dataset['train'], desc="Counting words"):
        text = sample['text']
        tokens = EURLexDataset.tokenize(text)
        word_counts.update(tokens)
    
    # Create vocabulary
    vocab = {'<pad>': 0, '<unk>': 1}
    for word, count in word_counts.most_common():
        if count >= min_freq and len(vocab) < vocab_size:
            vocab[word] = len(vocab)
    
    print(f"✓ Vocabulary built!")
    print(f"  Total unique words: {len(word_counts):,}")
    print(f"  Words in vocabulary: {len(vocab):,}")
    print(f"  Removed {len(word_counts) - len(vocab) + 2:,} rare/excess words")
    print()
    
    # Collect all unique labels
    print("Collecting labels...")
    all_labels = set()
    for split in ['train', 'validation', 'test']:
        for sample in hf_dataset[split]:
            all_labels.update(sample['labels'])
    
    # Create label map
    label_map = {label_id: i for i, label_id in enumerate(sorted(list(all_labels)))}
    num_labels = len(label_map)
    
    print(f"✓ Labels collected!")
    print(f"  Total unique labels: {num_labels}")
    print()
    
    # Calculate statistics
    print("Dataset statistics:")
    for split_name in ['train', 'validation', 'test']:
        split_data = hf_dataset[split_name]
        
        # Sample statistics
        num_samples = len(split_data)
        sample_indices = range(min(1000, num_samples))  # Sample for speed
        
        labels_per_sample = [len(split_data[i]['labels']) for i in sample_indices]
        text_lengths = [len(EURLexDataset.tokenize(split_data[i]['text'])) for i in sample_indices]
        
        print(f"  {split_name.capitalize()}:")
        print(f"    Samples: {num_samples:,}")
        print(f"    Avg labels/sample: {sum(labels_per_sample)/len(labels_per_sample):.2f}")
        print(f"    Avg text length: {sum(text_lengths)/len(text_lengths):.0f} words")
    
    print()
    
    # Create PyTorch datasets
    print("Creating PyTorch datasets...")
    train_dataset = EURLexDataset(hf_dataset['train'], vocab, max_length, label_map)
    val_dataset = EURLexDataset(hf_dataset['validation'], vocab, max_length, label_map)
    test_dataset = EURLexDataset(hf_dataset['test'], vocab, max_length, label_map)
    
    print("✓ Datasets created!")
    print()
    
    # Label names (just indices, as dataset doesn't provide actual names)
    label_names = sorted(list(all_labels))
    
    print("=" * 80)
    print("READY TO TRAIN!")
    print("=" * 80)
    print()
    
    return train_dataset, val_dataset, test_dataset, vocab, num_labels, label_names


if __name__ == '__main__':
    # Test data loading
    print("Testing EUR-Lex data loader...")
    print()
    
    train_ds, val_ds, test_ds, vocab, num_labels, label_names = load_eurlex_data(
        max_length=500,
        vocab_size=50000,
        min_freq=5,
        subset_size=100  # Small subset for testing
    )
    
    print(f"Train dataset: {len(train_ds)} samples")
    print(f"Val dataset: {len(val_ds)} samples")
    print(f"Test dataset: {len(test_ds)} samples")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of labels: {num_labels}")
    print()
    
    # Test getting a sample
    input_ids, labels = train_ds[0]
    print(f"Sample input shape: {input_ids.shape}")
    print(f"Sample labels shape: {labels.shape}")
    print(f"Number of active labels: {labels.sum().item()}")
    print()
    
    # Test DataLoader
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    batch_inputs, batch_labels = next(iter(train_loader))
    print(f"Batch input shape: {batch_inputs.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
    print()
    
    print("✅ Data loader test passed!")

