#!/bin/bash
#
# Script to run XML-CNN training in the FOREGROUND
# Use this if you want to see output directly in your terminal
# WARNING: Training will stop if you close the terminal or press Ctrl+C
#

# Configuration
DATA_DIR="data/AmazonCat-13K.raw"
SAVE_DIR="models_amazon_8xH100"
LOG_DIR="logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}.log"

# Create directories
mkdir -p "${SAVE_DIR}"
mkdir -p "${LOG_DIR}"

# Training parameters optimized for 8x H100 GPUs
BATCH_SIZE=128
EPOCHS=20
LEARNING_RATE=0.001
NUM_WORKERS=8

# Model parameters (from paper)
EMBEDDING_DIM=300
FILTER_SIZES="2 3 4 5"
NUM_FILTERS=128
NUM_POOLING_CHUNKS=3
HIDDEN_DIM=512
DROPOUT=0.5

# Training parameters
GRAD_CLIP=5.0
EARLY_STOPPING=5
MAX_LENGTH=500
MAX_VOCAB=50000
MIN_FREQ=2

echo "=========================================="
echo "XML-CNN Training on AmazonCat-13K"
echo "=========================================="
echo "Starting training at: $(date)"
echo "Configuration:"
echo "  Data dir: ${DATA_DIR}"
echo "  Save dir: ${SAVE_DIR}"
echo "  Log file: ${LOG_FILE}"
echo "  Batch size: ${BATCH_SIZE}"
echo "  Epochs: ${EPOCHS}"
echo "  GPUs: 8x NVIDIA H100 80GB"
echo ""
echo "⚠️  FOREGROUND MODE"
echo "Training output will be shown here"
echo "Press Ctrl+C to stop training"
echo "Output is also being saved to: ${LOG_FILE}"
echo "=========================================="
echo ""

# Activate conda environment if specified
if [ ! -z "$CONDA_ENV" ]; then
    echo "Activating conda environment: $CONDA_ENV"
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate $CONDA_ENV
    echo ""
fi

# Run training with tee to show output AND save to log
python train_amazon.py \
    --data_dir "${DATA_DIR}" \
    --save_dir "${SAVE_DIR}" \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --lr ${LEARNING_RATE} \
    --embedding_dim ${EMBEDDING_DIM} \
    --filter_sizes ${FILTER_SIZES} \
    --num_filters ${NUM_FILTERS} \
    --num_pooling_chunks ${NUM_POOLING_CHUNKS} \
    --hidden_dim ${HIDDEN_DIM} \
    --dropout ${DROPOUT} \
    --grad_clip ${GRAD_CLIP} \
    --early_stopping_patience ${EARLY_STOPPING} \
    --max_length ${MAX_LENGTH} \
    --max_vocab_size ${MAX_VOCAB} \
    --min_freq ${MIN_FREQ} \
    --num_workers ${NUM_WORKERS} \
    --device auto \
    --wandb_project xml-cnn-reproduction \
    --wandb_run_name "amazoncat13k-8xH100-full-${TIMESTAMP}" \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "Training finished at: $(date)"
echo "Log saved to: ${LOG_FILE}"
echo "Model saved to: ${SAVE_DIR}/best_model.pt"
echo "=========================================="


