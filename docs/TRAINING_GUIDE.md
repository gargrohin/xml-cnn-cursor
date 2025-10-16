# XML-CNN Training Guide

## Setup: Create Conda Environment

```bash
# Create new conda environment
conda create -n xml-cnn python=3.10 -y

# Activate it
conda activate xml-cnn

# Install PyTorch with CUDA support for H100 GPUs
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Install other dependencies
pip install numpy scipy scikit-learn tqdm wandb datasets

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPUs: {torch.cuda.device_count()}')"
```

---

## Option 1: Background Training (Recommended for Long Runs) 🌟

Run training in the background - it continues even if you disconnect from SSH.

```bash
# Set environment variable (adjust to your conda env name)
export CONDA_ENV=xml-cnn

# Start training in background
./run_training_background.sh
```

This will:
- ✅ Start training in background with `nohup`
- ✅ Automatically show you live progress
- ✅ Continue running even if you close terminal
- ✅ Save all output to `logs/training_TIMESTAMP.log`

**Monitor Progress:**
```bash
# Watch training progress (filtered for key metrics)
./run_training_monitor.sh

# Or view raw logs
tail -f logs/training_*.log

# Check GPU usage
watch -n 1 nvidia-smi
```

**Stop Training:**
```bash
kill $(cat logs/training_pid.txt)
```

---

## Option 2: Foreground Training (See Everything)

Run training in your current terminal - see all output directly.

```bash
# Set environment variable
export CONDA_ENV=xml-cnn

# Run training in foreground
./run_training_foreground.sh
```

⚠️ **Warning**: Training stops if you:
- Close the terminal
- Press Ctrl+C
- Lose SSH connection

**Best for:**
- Debugging
- Quick test runs
- When you want immediate feedback

---

## Option 3: Using tmux/screen (Best of Both Worlds)

Run in a detachable terminal session.

### Using tmux:
```bash
# Start a new tmux session
tmux new -s training

# Inside tmux, activate conda and run training
conda activate xml-cnn
./run_training_foreground.sh

# Detach from tmux: Press Ctrl+B, then D

# Reattach later:
tmux attach -t training

# Kill session when done:
tmux kill-session -t training
```

### Using screen:
```bash
# Start a new screen session
screen -S training

# Inside screen, activate conda and run training
conda activate xml-cnn
./run_training_foreground.sh

# Detach from screen: Press Ctrl+A, then D

# Reattach later:
screen -r training

# Kill session when done:
screen -X -S training quit
```

---

## What You'll See During Training

### Startup Output:
```
✓ Auto-selected: CUDA with 8 GPU(s)
  GPU 0: NVIDIA H100 80GB HBM3
  GPU 1: NVIDIA H100 80GB HBM3
  ...

Loading data/AmazonCat-13K.raw/trn.json.gz...
Building vocabulary...
✓ Vocabulary built!
  Total unique words: XXX,XXX
  Words in vocabulary: 50,000

Wrapping model with DataParallel for 8 GPUs
Model: XML-CNN
  Total parameters: 22,941,530
  Multi-GPU: DataParallel across 8 GPUs
  Effective batch size: 1024
```

### Training Progress (Every 50 Batches):
```
Training: 15%|███▌      | 1400/9267 [01:23<07:52, 16.63it/s, loss=0.0234, avg_loss=0.0245]
```

### End of Each Epoch:
```
Epoch 1/20
----------------------------------------
Train Loss: 0.0234
Val Loss: 0.0189
  P@1: 0.3245
  P@3: 0.2156
  P@5: 0.1678
  NDCG@1: 0.3245
  NDCG@3: 0.2598
  NDCG@5: 0.2401
Learning Rate: 0.001000
✓ Saved best model (P@1: 0.3245)
```

### Weights & Biases Logging:
Every 50 batches, you'll see metrics logged to W&B:
- `train/batch_loss`: Current batch loss
- `train/avg_loss`: Running average
- `train/running_avg_loss`: Last 50 batches average
- Plus epoch-level metrics: P@K, NDCG@K, learning rate

---

## Monitoring Commands

| Task | Command |
|------|---------|
| Watch training progress | `./run_training_monitor.sh` |
| View raw logs | `tail -f logs/training_*.log` |
| Check GPU usage | `watch -n 1 nvidia-smi` |
| Check if training is running | `ps aux \| grep train_amazon.py` |
| Find training PID | `cat logs/training_pid.txt` |
| Stop training | `kill $(cat logs/training_pid.txt)` |
| Check last 100 lines of log | `tail -100 logs/training_*.log` |

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"
```bash
# Make sure you activated the conda environment
conda activate xml-cnn

# Or set it in the script before running
export CONDA_ENV=xml-cnn
./run_training_background.sh
```

### "CUDA out of memory"
```bash
# Edit run_training_background.sh and reduce batch size
# Change: BATCH_SIZE=128
# To: BATCH_SIZE=64
```

### Training seems stuck
```bash
# Check if process is running
ps aux | grep train_amazon.py

# Check GPU usage (should be high)
nvidia-smi

# Check last lines of log for errors
tail -50 logs/training_*.log
```

### Want to restart training
```bash
# Stop current training
kill $(cat logs/training_pid.txt)

# Wait a moment
sleep 5

# Start fresh training
./run_training_background.sh
```

---

## Expected Timeline

With 8x H100 GPUs:
- **Data loading**: 5-10 minutes (first time)
- **Per epoch**: 20-30 minutes
- **Total training**: 5-8 hours (20 epochs)
- **Early stopping**: May finish sooner if converges

Progress tracking:
- ~9,267 batches per epoch
- Log update every 50 batches
- Checkpoint saved at each improvement

---

## After Training Completes

Check results:
```bash
# View final metrics
tail -100 logs/training_*.log | grep "best"

# Check saved model
ls -lh models_amazon_8xH100/best_model.pt

# View on Weights & Biases
# Project: xml-cnn-reproduction
# Run: amazoncat13k-8xH100-full-TIMESTAMP
```

---

## Quick Start Checklist

- [ ] Create conda environment: `conda create -n xml-cnn python=3.10`
- [ ] Install dependencies: PyTorch, numpy, scipy, sklearn, tqdm, wandb
- [ ] Verify GPU access: `python -c "import torch; print(torch.cuda.device_count())"`
- [ ] Set conda env: `export CONDA_ENV=xml-cnn`
- [ ] Launch training: `./run_training_background.sh`
- [ ] Monitor progress: `./run_training_monitor.sh`
- [ ] Check W&B dashboard for live metrics

---

**Ready to train!** 🚀


