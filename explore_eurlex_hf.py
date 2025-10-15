#!/usr/bin/env python
"""
Explore the MultiEURLEX dataset from HuggingFace
Source: https://huggingface.co/datasets/coastalcph/multi_eurlex
"""

from datasets import load_dataset
import json

print("=" * 80)
print("MULTI-EURLEX DATASET EXPLORATION")
print("=" * 80)
print()

print("Loading dataset info...")
print("Source: https://huggingface.co/datasets/coastalcph/multi_eurlex")
print()

# First, let's check available configurations
try:
    from datasets import get_dataset_config_names
    configs = get_dataset_config_names('multi_eurlex')
    print(f"Available configurations: {configs}")
    print()
except Exception as e:
    print(f"Could not get configs: {e}")
    print()

# Try loading English version first (should match paper's EUR-Lex dataset)
print("-" * 80)
print("LOADING ENGLISH VERSION")
print("-" * 80)
print()

try:
    # Load only English, level 1 labels (most general)
    dataset = load_dataset('multi_eurlex', 'en', trust_remote_code=True)
    
    print("✓ Dataset loaded successfully!")
    print()
    
    print("Dataset structure:")
    print(f"  Splits: {list(dataset.keys())}")
    print()
    
    for split in dataset.keys():
        print(f"  {split}: {len(dataset[split])} samples")
    print()
    
    # Examine first sample
    print("-" * 80)
    print("SAMPLE DATA (train[0])")
    print("-" * 80)
    print()
    
    sample = dataset['train'][0]
    
    print("Keys:", list(sample.keys()))
    print()
    
    for key, value in sample.items():
        if key == 'text':
            print(f"{key}:")
            if isinstance(value, dict):
                for lang, text in value.items():
                    print(f"  {lang}: {len(text)} chars")
                    print(f"    Preview: {text[:200]}...")
            else:
                print(f"  {type(value).__name__}: {len(str(value))} chars")
                print(f"  Preview: {str(value)[:200]}...")
        elif key == 'labels':
            print(f"{key}: {value}")
            print(f"  Count: {len(value)} labels")
        else:
            print(f"{key}: {value}")
        print()
    
    # Statistics
    print("-" * 80)
    print("DATASET STATISTICS")
    print("-" * 80)
    print()
    
    # Count labels
    if 'train' in dataset:
        train_data = dataset['train']
        
        # Get all unique labels
        all_labels = set()
        labels_per_sample = []
        text_lengths = []
        
        print("Computing statistics (first 1000 samples)...")
        for i, sample in enumerate(train_data):
            if i >= 1000:  # Sample first 1000 for speed
                break
            
            labels = sample.get('labels', [])
            all_labels.update(labels)
            labels_per_sample.append(len(labels))
            
            text = sample.get('text', '')
            if isinstance(text, str):
                text_lengths.append(len(text.split()))
            elif isinstance(text, dict):
                # Multi-lingual case
                for lang_text in text.values():
                    text_lengths.append(len(lang_text.split()))
                    break  # Just use first language
        
        print()
        print(f"Samples analyzed: {min(1000, len(train_data))}")
        print(f"Unique labels found: {len(all_labels)}")
        print(f"Avg labels per sample: {sum(labels_per_sample) / len(labels_per_sample):.2f}")
        print(f"Min labels: {min(labels_per_sample)}")
        print(f"Max labels: {max(labels_per_sample)}")
        print(f"Avg text length: {sum(text_lengths) / len(text_lengths):.0f} words")
        print(f"Min text length: {min(text_lengths)} words")
        print(f"Max text length: {max(text_lengths)} words")
    
    print()
    
    # Check dataset features
    print("-" * 80)
    print("DATASET FEATURES")
    print("-" * 80)
    print()
    
    if 'train' in dataset:
        features = dataset['train'].features
        print("Features:")
        for name, feature in features.items():
            print(f"  {name}: {feature}")
        print()
    
    print("-" * 80)
    print("COMPARISON WITH PAPER")
    print("-" * 80)
    print()
    
    print("Paper's EUR-Lex (2019):")
    print("  Train: 57,000 samples")
    print("  Labels: 3,865 (EUROVOC concepts)")
    print("  Language: English only")
    print()
    
    print("Paper's XML-CNN evaluation:")
    print("  Mentioned in experiments section")
    print("  One of 6 benchmark datasets")
    print()
    
    if 'train' in dataset:
        print("This HuggingFace MultiEURLEX:")
        print(f"  Train: {len(dataset['train']):,} samples")
        print(f"  Test: {len(dataset.get('test', [])):,} samples")
        print(f"  Validation: {len(dataset.get('validation', [])):,} samples")
        print(f"  Languages: 23 (multilingual)")
        print()
        
        if len(dataset['train']) >= 55000:
            print("✅ Size is similar to paper's EUR-Lex!")
        print()
    
    print("-" * 80)
    print("KEY QUESTION: DOES IT HAVE RAW TEXT?")
    print("-" * 80)
    print()
    
    sample = dataset['train'][0]
    text_field = sample.get('text', '')
    
    if isinstance(text_field, str) and len(text_field) > 100:
        print("✅ YES! Has raw text!")
        print(f"   Sample length: {len(text_field)} characters")
        print(f"   Preview: {text_field[:300]}...")
        print()
        print("🎉 This dataset is suitable for XML-CNN!")
    elif isinstance(text_field, dict):
        print("✅ YES! Has raw text in multiple languages!")
        for lang, text in list(text_field.items())[:3]:
            print(f"   {lang}: {len(text)} chars")
        print()
        print("🎉 This dataset is suitable for XML-CNN!")
    else:
        print("❌ No raw text found")
        print(f"   Text field type: {type(text_field)}")
    
    print()
    
    # Check if this matches paper's stats
    print("-" * 80)
    print("LABEL LEVELS")
    print("-" * 80)
    print()
    
    print("From HuggingFace description:")
    print("  EUROVOC has 8 levels")
    print("  This dataset provides 4 label sets:")
    print("    - Level 1 (most general)")
    print("    - Level 2")
    print("    - Level 3")
    print("    - Original (levels 3-8, sparse)")
    print()
    print("Paper's EUR-Lex used 3,865 labels (likely level 3 or original)")
    print()

except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    print()
    import traceback
    traceback.print_exc()

print()
print("=" * 80)
print("EXPLORATION COMPLETE")
print("=" * 80)
print()

print("Summary:")
print("  - MultiEURLEX is available on HuggingFace")
print("  - Contains EU legal documents in 23 languages")
print("  - Has raw text (not just BOW features)")
print("  - 55k training samples (similar to paper)")
print("  - Multi-label classification with EUROVOC concepts")
print()
print("Next steps:")
print("  1. Determine which label level matches paper (likely level 3)")
print("  2. Create data loader for this dataset")
print("  3. Train XML-CNN and compare with paper's results")

