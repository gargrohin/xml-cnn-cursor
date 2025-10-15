#!/usr/bin/env python
"""
Corrected training time estimation for AmazonCat-13K
"""

print("=" * 80)
print("CORRECTED TRAINING TIME ESTIMATION")
print("=" * 80)
print()

# From test run - actual training loop times
# Epoch 1: 65s for 63 batches
# Epoch 2: 93s for 63 batches (slower due to gradient accumulation)
# But note: includes all overhead

test_samples = 1000
test_batch_size = 16
test_batches = 63
epoch1_time = 65  # seconds
epoch2_time = 93  # seconds

# Better estimate: use seconds per batch
time_per_batch_e1 = epoch1_time / test_batches
time_per_batch_e2 = epoch2_time / test_batches
time_per_batch_avg = (time_per_batch_e1 + time_per_batch_e2) / 2

print("Test Run Analysis:")
print(f"  Epoch 1: {epoch1_time}s for {test_batches} batches = {time_per_batch_e1:.2f}s/batch")
print(f"  Epoch 2: {epoch2_time}s for {test_batches} batches = {time_per_batch_e2:.2f}s/batch")
print(f"  Average: {time_per_batch_avg:.2f}s/batch")
print()

# Full dataset
full_train_samples = 1186239
full_test_samples = 306782
batch_size = 32
epochs = 20

full_train_batches = (full_train_samples + batch_size - 1) // batch_size
full_test_batches = (full_test_samples + batch_size - 1) // batch_size

print("Full Dataset:")
print(f"  Train samples: {full_train_samples:,}")
print(f"  Test samples: {full_test_samples:,}")
print(f"  Batch size: {batch_size}")
print(f"  Train batches: {full_train_batches:,}")
print(f"  Test batches: {full_test_batches:,}")
print()

# Scale by batch size (larger batches are more efficient)
# batch_size 16 → 32 means 2x data per batch, but not 2x slower
# Typically ~1.3-1.5x slower for 2x data
batch_size_factor = (batch_size / test_batch_size) ** 0.7  # Sub-linear scaling

time_per_batch_full = time_per_batch_avg * batch_size_factor

print(f"Adjusted time per batch (batch_size={batch_size}): {time_per_batch_full:.2f}s/batch")
print()

# Calculate epoch times
train_time_per_epoch = full_train_batches * time_per_batch_full
eval_time_per_epoch = full_test_batches * time_per_batch_full * 0.8  # Eval is faster (no backprop)

total_time_per_epoch = train_time_per_epoch + eval_time_per_epoch

print("=" * 80)
print("TIME ESTIMATES (on MPS)")
print("=" * 80)
print()

print("Per Epoch:")
print(f"  Training: {train_time_per_epoch:.0f}s = {train_time_per_epoch/60:.1f} min = {train_time_per_epoch/3600:.2f} hours")
print(f"  Evaluation: {eval_time_per_epoch:.0f}s = {eval_time_per_epoch/60:.1f} min = {eval_time_per_epoch/3600:.2f} hours")
print(f"  Total: {total_time_per_epoch:.0f}s = {total_time_per_epoch/60:.1f} min = {total_time_per_epoch/3600:.2f} hours")
print()

total_training_time = total_time_per_epoch * epochs

print(f"Full Training ({epochs} epochs):")
print(f"  {total_training_time:.0f}s = {total_training_time/60:.0f} min = {total_training_time/3600:.1f} hours")
print()

# Different scenarios
print("=" * 80)
print("TRAINING SCENARIOS")
print("=" * 80)
print()

scenarios = [
    ("Quick test", 5),
    ("Standard", 20),
    ("Extended", 30),
]

for name, n_epochs in scenarios:
    time = total_time_per_epoch * n_epochs
    hours = time / 3600
    print(f"{name:15s} ({n_epochs:2d} epochs): {hours:5.1f} hours")

print()

# Batch size comparison
print("=" * 80)
print("BATCH SIZE COMPARISON")
print("=" * 80)
print()

for bs in [16, 32, 64, 128]:
    batches = (full_train_samples + bs - 1) // bs
    bs_factor = (bs / test_batch_size) ** 0.7
    time_per_batch_bs = time_per_batch_avg * bs_factor
    time_per_epoch_bs = batches * time_per_batch_bs
    print(f"Batch {bs:3d}: {time_per_epoch_bs/3600:.2f} hrs/epoch ({batches:,} batches, {time_per_batch_bs:.2f}s/batch)")

print()

# Early stopping impact
print("=" * 80)
print("WITH EARLY STOPPING (patience=3)")
print("=" * 80)
print()

for n_epochs, case in [(10, "Fast convergence"), (15, "Normal"), (20, "Full run")]:
    time = total_time_per_epoch * n_epochs
    print(f"{case:20s}: {n_epochs:2d} epochs = {time/3600:.1f} hours")

print()

# Practical recommendations
print("=" * 80)
print("PRACTICAL RECOMMENDATIONS")
print("=" * 80)
print()

print("✓ Recommended: batch_size=32, epochs=20")
print(f"  Expected time: {total_training_time/3600:.1f} hours")
print(f"  Can run overnight or over a weekend")
print()

if total_training_time/3600 > 24:
    print("⚠️  This will take more than 24 hours!")
    print()
    print("  Options to speed up:")
    larger_bs_time = total_time_per_epoch * ((64 / test_batch_size) ** 0.7 / batch_size_factor) * epochs
    print(f"  1. Use batch_size=64: ~{larger_bs_time/3600:.1f} hours")
    print(f"  2. Use batch_size=128: ~{larger_bs_time/2/3600:.1f} hours")
    print(f"  3. Reduce epochs to 10-15 (with early stopping)")
    print(f"     10 epochs: ~{10 * total_time_per_epoch/3600:.1f} hours")
    print()

print("Memory requirements:")
print("  batch_size=32: ~8 GB")
print("  batch_size=64: ~12 GB")  
print("  batch_size=128: ~20 GB")
print()

print("=" * 80)
print("RECOMMENDED COMMAND")
print("=" * 80)
print()
print("For fastest reasonable training:")
print("  python train_amazon.py --batch_size 64 --epochs 20")
print()
print("For overnight run:")
print("  python train_amazon.py --batch_size 32 --epochs 15")
print()
print("For quick experiment:")
print("  python train_amazon.py --batch_size 128 --epochs 10")
print()

