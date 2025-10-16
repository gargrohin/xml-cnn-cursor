#!/bin/bash
#
# DRY RUN: Quick test to verify training works without errors
# Uses small subset of data, no wandb, minimal epochs
#

# Configuration
DATA_DIR="data/AmazonCat-13K.raw"
SAVE_DIR="models_test_dryrun"
LOG_DIR="logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/dryrun_${TIMESTAMP}.log"

# Create directories
mkdir -p "${SAVE_DIR}"
mkdir -p "${LOG_DIR}"

# Test parameters - SMALL for quick testing
BATCH_SIZE=16        # Small batch
EPOCHS=2             # Just 2 epochs
NUM_WORKERS=2        # Fewer workers
TEST_SAMPLES=1000    # Only 1000 training samples!

echo "=========================================="
echo "XML-CNN DRY RUN TEST"
echo "=========================================="
echo "This is a quick test with:"
echo "  - Only ${TEST_SAMPLES} training samples"
echo "  - ${EPOCHS} epochs"
echo "  - Batch size: ${BATCH_SIZE}"
echo "  - NO Weights & Biases logging"
echo "  - Output shown in terminal"
echo ""
echo "Purpose: Verify everything works without errors"
echo "=========================================="
echo ""

# Activate conda environment if specified
if [ ! -z "$CONDA_ENV" ]; then
    echo "Activating conda environment: $CONDA_ENV"
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate $CONDA_ENV
    echo ""
fi

echo "Starting dry run at: $(date)"
echo "Log will be saved to: ${LOG_FILE}"
echo ""
echo "=========================================="
echo ""

# Run training with test mode (subset of data) and no wandb
python train_amazon.py \
    --data_dir "${DATA_DIR}" \
    --save_dir "${SAVE_DIR}" \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --lr 0.001 \
    --embedding_dim 300 \
    --filter_sizes 2 3 4 5 \
    --num_filters 128 \
    --num_pooling_chunks 3 \
    --hidden_dim 512 \
    --dropout 0.5 \
    --grad_clip 5.0 \
    --early_stopping_patience 5 \
    --max_length 500 \
    --max_vocab_size 50000 \
    --min_freq 2 \
    --num_workers ${NUM_WORKERS} \
    --device auto \
    --test_mode \
    --test_samples ${TEST_SAMPLES} \
    --no_wandb \
    2>&1 | tee "${LOG_FILE}"

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ DRY RUN COMPLETED SUCCESSFULLY!"
    echo "=========================================="
    echo ""
    echo "No errors detected. You're ready for full training!"
    echo ""
    echo "Next steps:"
    echo "  1. Review the output above"
    echo "  2. Check that GPUs were detected and used"
    echo "  3. Verify metrics look reasonable"
    echo ""
    echo "To start full training:"
    echo "  export CONDA_ENV=xml-cnn"
    echo "  ./run_training_background.sh"
else
    echo "❌ DRY RUN FAILED WITH ERRORS"
    echo "=========================================="
    echo ""
    echo "Please check the errors above and fix them before full training."
    echo ""
    echo "Common issues:"
    echo "  - ModuleNotFoundError: activate conda environment"
    echo "  - CUDA errors: check nvidia-smi"
    echo "  - Data not found: check data/AmazonCat-13K.raw/ exists"
fi
echo ""
echo "Log saved to: ${LOG_FILE}"
echo "Test model saved to: ${SAVE_DIR}/"
echo ""


