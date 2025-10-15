#!/usr/bin/env python
"""
Estimate training time for full AmazonCat-13K dataset
"""

print("=" * 80)
print("TRAINING TIME ESTIMATION FOR AMAZONCAT-13K")
print("=" * 80)
print()

# From test run
test_samples = 1000
test_batches = 63  # 1000 samples / 16 batch_size ≈ 63 batches
test_time_epoch1 = 65  # seconds (from test output: 01:05)
test_time_epoch2 = 93  # seconds (from test output: 01:33)
test_avg_time = (test_time_epoch1 + test_time_epoch2) / 2
test_evaluation_time = 34  # seconds per evaluation

# Full dataset
full_train_samples = 1186239
full_test_samples = 306782
batch_size = 32  # default batch size
epochs = 20  # default epochs

print("Test Run Statistics:")
print(f"  Samples: {test_samples:,}")
print(f"  Batches: {test_batches}")
print(f"  Epoch 1 time: {test_time_epoch1}s")
print(f"  Epoch 2 time: {test_time_epoch2}s")
print(f"  Avg epoch time: {test_avg_time:.1f}s")
print(f"  Evaluation time: {test_evaluation_time}s")
print()

# Calculate time per sample
time_per_sample = test_avg_time / test_samples
print(f"Time per sample: {time_per_sample:.4f}s = {time_per_sample * 1000:.2f}ms")
print()

# Calculate full dataset
full_batches = (full_train_samples + batch_size - 1) // batch_size
print("Full Dataset Configuration:")
print(f"  Training samples: {full_train_samples:,}")
print(f"  Test samples: {full_test_samples:,}")
print(f"  Batch size: {batch_size}")
print(f"  Batches per epoch: {full_batches:,}")
print(f"  Number of epochs: {epochs}")
print()

# Estimate training time
# Training is slower initially (data loading, model warmup), so use a scaling factor
scaling_factor = 1.2  # Account for first epoch being slower
time_per_epoch_train = (full_train_samples / test_samples) * test_avg_time * scaling_factor
time_per_epoch_eval = (full_test_samples / (test_samples // 5)) * test_evaluation_time

time_per_epoch_total = time_per_epoch_train + time_per_epoch_eval
total_training_time = time_per_epoch_total * epochs

print("=" * 80)
print("TIME ESTIMATES (on MPS)")
print("=" * 80)
print()

print("Per Epoch:")
print(f"  Training: {time_per_epoch_train:.0f}s = {time_per_epoch_train/60:.1f} min")
print(f"  Evaluation: {time_per_epoch_eval:.0f}s = {time_per_epoch_eval/60:.1f} min")
print(f"  Total: {time_per_epoch_total:.0f}s = {time_per_epoch_total/60:.1f} min")
print()

print("Full Training (20 epochs):")
print(f"  Total time: {total_training_time:.0f}s")
print(f"  = {total_training_time/60:.1f} minutes")
print(f"  = {total_training_time/3600:.1f} hours")
print()

# Different scenarios
print("=" * 80)
print("SCENARIOS")
print("=" * 80)
print()

scenarios = [
    ("Quick test (5 epochs)", 5),
    ("Standard (20 epochs)", 20),
    ("Extended (30 epochs)", 30),
    ("Full convergence (50 epochs)", 50),
]

for name, n_epochs in scenarios:
    time = time_per_epoch_total * n_epochs
    print(f"{name}:")
    print(f"  {time/3600:.1f} hours ({time/60:.0f} minutes)")
    print()

# Batch size impact
print("=" * 80)
print("BATCH SIZE IMPACT")
print("=" * 80)
print()

print("Larger batch = faster training (fewer gradient updates)")
print("But may need more epochs to converge")
print()

batch_sizes = [16, 32, 64, 128]
for bs in batch_sizes:
    batches = (full_train_samples + bs - 1) // bs
    # Larger batches are slightly more efficient
    efficiency = min(1.0, 0.7 + (bs / 256))  
    time_est = (batches / full_batches) * time_per_epoch_train / efficiency
    print(f"Batch size {bs:3d}: {time_est/60:.1f} min/epoch ({batches:,} batches)")

print()

# Early stopping
print("=" * 80)
print("WITH EARLY STOPPING")
print("=" * 80)
print()

print("Early stopping (patience=3) may stop training early if validation")
print("metric doesn't improve for 3 consecutive epochs.")
print()
print("Typical scenarios:")
print(f"  Best case (converges in 10 epochs): {10 * time_per_epoch_total/3600:.1f} hours")
print(f"  Average case (15 epochs): {15 * time_per_epoch_total/3600:.1f} hours")
print(f"  Worst case (full 20 epochs): {20 * time_per_epoch_total/3600:.1f} hours")
print()

# Recommendations
print("=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)
print()
print("1. Start with default settings (batch_size=32, epochs=20)")
print(f"   Expected time: {total_training_time/3600:.1f} hours")
print()
print("2. Run overnight or during work hours")
print()
print("3. Use larger batch size (64 or 128) if you want faster training")
print("   and have enough memory")
print()
print("4. Enable early stopping (already default with patience=3)")
print("   to save time if model converges early")
print()
print("5. Monitor first epoch carefully - if it's much slower than")
print("   expected, consider reducing batch size or max_length")
print()

# Memory estimates
print("=" * 80)
print("MEMORY ESTIMATES")
print("=" * 80)
print()
print("Model size: 87.6 MB")
print(f"Batch size 32: ~6-8 GB GPU memory")
print(f"Batch size 64: ~10-12 GB GPU memory")
print(f"Batch size 128: ~16-20 GB GPU memory")
print()
print("Your MacBook's unified memory should handle batch_size=32 easily.")
print()

print("=" * 80)
print("QUICK REFERENCE")
print("=" * 80)
print()
print(f"Expected training time: {total_training_time/3600:.1f} hours")
print(f"Time per epoch: {time_per_epoch_total/60:.1f} minutes")
print()
print("Command to start:")
print("  python train_amazon.py --epochs 20 --batch_size 32")
print()
print("=" * 80)

