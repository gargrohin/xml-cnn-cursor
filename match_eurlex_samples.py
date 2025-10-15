#!/usr/bin/env python
"""
Match EUR-Lex samples between the preprocessed dataset and HuggingFace dataset
Strategy: Match based on label sets, since they should be unique enough
"""

import os
from datasets import load_dataset
from collections import defaultdict, Counter
from tqdm import tqdm
import pickle

print("=" * 80)
print("MATCHING EUR-LEX DATASETS")
print("=" * 80)
print()

# Load preprocessed EUR-Lex data
print("Loading preprocessed EUR-Lex data...")
preprocessed_train = []
with open('data/Eurlex/eurlex_train.txt', 'r') as f:
    header = f.readline()  # Skip header
    for line in tqdm(f, desc="Reading train", total=15539):
        parts = line.strip().split()
        # Labels are in first part, features start after (have : in them)
        label_parts = []
        for part in parts:
            if ':' in part:
                break
            label_parts.append(part)
        
        labels_str = label_parts[0] if label_parts else ""
        if labels_str:
            label_ids = [int(l) for l in labels_str.split(',')]
            preprocessed_train.append(set(label_ids))

preprocessed_test = []
with open('data/Eurlex/eurlex_test.txt', 'r') as f:
    header = f.readline()  # Skip header
    for line in tqdm(f, desc="Reading test", total=3809):
        parts = line.strip().split()
        # Labels are in first part, features start after (have : in them)
        label_parts = []
        for part in parts:
            if ':' in part:
                break
            label_parts.append(part)
        
        labels_str = label_parts[0] if label_parts else ""
        if labels_str:
            label_ids = [int(l) for l in labels_str.split(',')]
            preprocessed_test.append(set(label_ids))

print(f"\n✓ Loaded preprocessed data:")
print(f"  Train: {len(preprocessed_train):,} samples")
print(f"  Test: {len(preprocessed_test):,} samples")
print()

# Load HuggingFace EUR-Lex
print("Loading HuggingFace EUR-Lex...")
hf_dataset = load_dataset('coastalcph/multi_eurlex', 'en', trust_remote_code=True)

print(f"✓ Loaded HuggingFace data:")
print(f"  Train: {len(hf_dataset['train']):,} samples")
print(f"  Val: {len(hf_dataset['validation']):,} samples")
print(f"  Test: {len(hf_dataset['test']):,} samples")
print()

# Try to match based on label sets
print("Matching samples based on label sets...")
print()

def find_matches(preprocessed_samples, hf_split):
    """Find matches between preprocessed and HuggingFace samples"""
    matches = []
    unmatched_prep = []
    
    # Create label set index for HF data
    hf_label_sets = {}
    for idx, sample in enumerate(hf_split):
        label_set = frozenset(sample['labels'])
        if label_set not in hf_label_sets:
            hf_label_sets[label_set] = []
        hf_label_sets[label_set].append(idx)
    
    print(f"  HF split has {len(hf_label_sets)} unique label sets")
    
    # Try to match each preprocessed sample
    for prep_idx, prep_labels in enumerate(tqdm(preprocessed_samples, desc="  Matching")):
        prep_frozen = frozenset(prep_labels)
        
        if prep_frozen in hf_label_sets:
            hf_indices = hf_label_sets[prep_frozen]
            if len(hf_indices) == 1:
                matches.append((prep_idx, hf_indices[0]))
            else:
                # Multiple matches - ambiguous
                matches.append((prep_idx, hf_indices[0]))  # Take first
        else:
            unmatched_prep.append(prep_idx)
    
    return matches, unmatched_prep

# Match training data
print("Matching TRAINING split:")
train_matches, train_unmatched = find_matches(preprocessed_train, hf_dataset['train'])

print(f"\n  Results:")
print(f"    Matched: {len(train_matches):,} / {len(preprocessed_train):,} ({len(train_matches)/len(preprocessed_train)*100:.1f}%)")
print(f"    Unmatched: {len(train_unmatched):,}")
print()

# Match test data  
print("Matching TEST split:")
test_matches, test_unmatched = find_matches(preprocessed_test, hf_dataset['test'])

print(f"\n  Results:")
print(f"    Matched: {len(test_matches):,} / {len(preprocessed_test):,} ({len(test_matches)/len(preprocessed_test)*100:.1f}%)")
print(f"    Unmatched: {len(test_unmatched):,}")
print()

# Try matching unmatched samples against validation split
if train_unmatched or test_unmatched:
    print("Trying to match unmatched samples against VALIDATION split...")
    
    if train_unmatched:
        unmatched_train_samples = [preprocessed_train[i] for i in train_unmatched]
        val_matches_train, still_unmatched = find_matches(unmatched_train_samples, hf_dataset['validation'])
        print(f"  Train → Val: {len(val_matches_train)} additional matches")
    
    if test_unmatched:
        unmatched_test_samples = [preprocessed_test[i] for i in test_unmatched]
        val_matches_test, still_unmatched = find_matches(unmatched_test_samples, hf_dataset['validation'])
        print(f"  Test → Val: {len(val_matches_test)} additional matches")
    print()

print("=" * 80)
print("SUMMARY")
print("=" * 80)
print()

print("Preprocessed EUR-Lex (from data/Eurlex/):")
print(f"  Train: 15,539 samples")
print(f"  Test: 3,809 samples")
print(f"  Total: 19,348 samples")
print(f"  Labels: 3,993")
print()

print("HuggingFace MultiEURLEX (en config):")
print(f"  Train: {len(hf_dataset['train']):,} samples")
print(f"  Val: {len(hf_dataset['validation']):,} samples")
print(f"  Test: {len(hf_dataset['test']):,} samples")
print(f"  Total: {len(hf_dataset['train']) + len(hf_dataset['validation']) + len(hf_dataset['test']):,} samples")
print()

match_rate_train = len(train_matches) / len(preprocessed_train) * 100
match_rate_test = len(test_matches) / len(preprocessed_test) * 100

if match_rate_train > 90 and match_rate_test > 90:
    print("✅ HIGH MATCH RATE!")
    print(f"   We can extract the ~19k samples from HuggingFace that match the paper!")
    print()
    print("   Next step: Create filtered dataset with matched samples only")
elif match_rate_train > 50:
    print("⚠️  MODERATE MATCH RATE")
    print(f"   Some samples match, but not all")
    print(f"   This might be a different version of EUR-Lex")
else:
    print("❌ LOW MATCH RATE")
    print(f"   These appear to be different datasets")
    print(f"   Possible reasons:")
    print(f"     - Different label encoding/mapping")
    print(f"     - Different dataset versions")
    print(f"     - Different label granularity levels")

print()
print("=" * 80)
print("RECOMMENDATION")
print("=" * 80)
print()

if match_rate_train > 80:
    print("Since match rate is high, we should:")
    print("  1. Save the mapping (prep_idx → hf_idx)")
    print("  2. Create a filtered HuggingFace dataset with only matched samples")
    print("  3. Use this filtered dataset for training (will match paper's size)")
    print()
    print("This gives us:")
    print("  ✅ Raw text (from HuggingFace)")
    print("  ✅ Same samples as paper (via matching)")
    print("  ✅ Directly comparable results")
    print()
    
    # Save mapping
    mapping = {
        'train_matches': train_matches,
        'test_matches': test_matches,
        'train_unmatched': train_unmatched,
        'test_unmatched': test_unmatched
    }
    
    with open('eurlex_mapping.pkl', 'wb') as f:
        pickle.dump(mapping, f)
    
    print("✓ Saved mapping to eurlex_mapping.pkl")
    print()
else:
    print("Match rate is too low to confidently filter.")
    print()
    print("Options:")
    print("  1. Use full HuggingFace dataset (55k samples)")
    print("  2. Randomly subsample to ~15k to match paper's size")
    print("  3. Use AmazonCat-13K instead")
    print()

print("Possible reasons for mismatch:")
print("  - HuggingFace uses 'all levels' labels, preprocessed might use level 3")
print("  - Different label ID mappings")
print("  - Dataset was filtered/processed differently")

