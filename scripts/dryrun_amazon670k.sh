#!/bin/bash
################################################################################
# Dry Run Script for XML-CNN on Amazon-670K
################################################################################
#
# Quick test run to verify:
#   - Dataset loading works
#   - Word2Vec embeddings load correctly
#   - Model architecture is correct
#   - Training loop runs without errors
#
# Uses: 1000 samples, 2 epochs, no W&B logging
# Expected time: 5-10 minutes on 8x H100
#
################################################################################

set -e

WORD2VEC_PATH="embeddings/GoogleNews-vectors-negative300.bin.gz"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/dryrun_amazon670k_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "XML-CNN DRY RUN: Amazon-670K with Word2Vec"
echo "================================================================================"
echo ""
echo "Quick test with 1000 samples, 2 epochs"
echo "Word2Vec: ${WORD2VEC_PATH}"
echo "Log file: ${LOG_FILE}"
echo ""

# Check Word2Vec
if [ ! -f "${WORD2VEC_PATH}" ]; then
    echo "❌ ERROR: Word2Vec embeddings not found"
    echo "Run: bash scripts/download_word2vec.sh"
    exit 1
fi

echo "✓ Word2Vec found"
echo ""
echo "Starting dry run..."
echo ""

# Activate environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate xml-cnn

# Run dry run
python train_amazon670k.py \
    --data_dir data/Amazon-670K.raw \
    --test_mode \
    --test_samples 1000 \
    --word2vec_path ${WORD2VEC_PATH} \
    --epochs 2 \
    --batch_size 32 \
    --device auto \
    --no_wandb \
    --num_workers 4 | tee "${LOG_FILE}"

echo ""
echo "================================================================================"
echo "Dry run completed!"
echo "================================================================================"
echo ""
echo "If no errors, you're ready to run full training:"
echo "  bash scripts/train_amazon670k_word2vec.sh"
echo ""

