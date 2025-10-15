#!/usr/bin/env python
"""
Explore AmazonCat-13K dataset to check if it contains raw text
"""
import gzip
import json
import os

print("=" * 80)
print("AMAZONCAT-13K DATASET EXPLORATION")
print("=" * 80)
print()

data_dir = "data/AmazonCat-13K.raw"

print(f"Dataset directory: {data_dir}")
print()

# List files
print("Files in dataset:")
for f in os.listdir(data_dir):
    fpath = os.path.join(data_dir, f)
    size = os.path.getsize(fpath)
    size_mb = size / (1024 * 1024)
    print(f"  {f:20s} {size_mb:>8.2f} MB")
print()

# Examine training data
print("-" * 80)
print("TRAINING DATA (trn.json.gz)")
print("-" * 80)

trn_path = os.path.join(data_dir, "trn.json.gz")

print(f"Opening {trn_path}...")
print()

with gzip.open(trn_path, 'rt', encoding='utf-8') as f:
    # Read first few samples
    print("First 3 samples:")
    print()
    
    for i in range(3):
        line = f.readline()
        if not line:
            break
        
        sample = json.loads(line)
        
        print(f"Sample {i+1}:")
        print(f"  Keys: {list(sample.keys())}")
        
        for key, value in sample.items():
            if isinstance(value, str):
                preview = value[:100] + "..." if len(value) > 100 else value
                print(f"  {key}: {preview}")
            elif isinstance(value, list):
                print(f"  {key}: {value}")
            else:
                print(f"  {key}: {value}")
        print()

print("-" * 80)
print("Counting total samples...")
print("-" * 80)

# Count train samples
with gzip.open(trn_path, 'rt', encoding='utf-8') as f:
    train_count = sum(1 for _ in f)

print(f"Training samples: {train_count:,}")

# Count test samples
tst_path = os.path.join(data_dir, "tst.json.gz")
with gzip.open(tst_path, 'rt', encoding='utf-8') as f:
    test_count = sum(1 for _ in f)

print(f"Test samples: {test_count:,}")
print()

# Check label file
print("-" * 80)
print("LABEL FILE (Yf.txt)")
print("-" * 80)

label_path = os.path.join(data_dir, "Yf.txt")
with open(label_path, 'r', encoding='latin-1') as f:  # Try latin-1 encoding
    labels = f.readlines()

print(f"Number of labels: {len(labels)}")
print(f"First 10 labels:")
for i, label in enumerate(labels[:10]):
    print(f"  {i}: {label.strip()}")
print()

# Analyze a full sample to understand structure
print("-" * 80)
print("DETAILED SAMPLE ANALYSIS")
print("-" * 80)

with gzip.open(trn_path, 'rt', encoding='utf-8') as f:
    sample = json.loads(f.readline())
    
    print("Sample structure:")
    for key, value in sample.items():
        print(f"\n{key}:")
        print(f"  Type: {type(value).__name__}")
        if isinstance(value, str):
            print(f"  Length: {len(value)} characters")
            print(f"  Preview: {value[:200]}...")
        elif isinstance(value, list):
            print(f"  Length: {len(value)} items")
            print(f"  Items: {value}")
        else:
            print(f"  Value: {value}")

print()
print("-" * 80)
print("COMPARISON WITH PAPER")
print("-" * 80)
print()

print("Paper mentions 'Amazon-12K' dataset:")
print(f"  Expected ~12,277 labels")
print()
print(f"This dataset (AmazonCat-13K):")
print(f"  Has {len(labels)} labels")
print(f"  Has {train_count:,} training samples")
print(f"  Has {test_count:,} test samples")
print()

if len(labels) > 12000 and len(labels) < 14000:
    print("✅ Label count is close! This might be the right dataset.")
else:
    print("⚠️  Label count differs from expected ~12,277")

print()
print("-" * 80)
print("KEY QUESTION: DOES IT HAVE RAW TEXT?")
print("-" * 80)
print()

# Check if it has text content
with gzip.open(trn_path, 'rt', encoding='utf-8') as f:
    sample = json.loads(f.readline())
    
    has_text = False
    text_field = None
    
    for key in ['text', 'title', 'content', 'review', 'description', 'raw_text']:
        if key in sample:
            has_text = True
            text_field = key
            break
    
    if has_text:
        print(f"✅ YES! Found text field: '{text_field}'")
        print(f"   Sample text ({len(sample[text_field])} chars):")
        print(f"   {sample[text_field][:300]}...")
        print()
        print("🎉 We can use this dataset for XML-CNN!")
    else:
        print("❌ No obvious text field found")
        print("   Available fields:", list(sample.keys()))
        print()
        print("   Let's check if any field contains substantial text...")
        for key, value in sample.items():
            if isinstance(value, str) and len(value) > 50:
                print(f"   '{key}' has {len(value)} characters - might be text!")

print()
print("=" * 80)
print("EXPLORATION COMPLETE")
print("=" * 80)

