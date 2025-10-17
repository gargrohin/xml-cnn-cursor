#!/bin/bash
################################################################################
# Training Script for XML-CNN on Amazon-670K with Pre-trained Word2Vec
################################################################################
#
# This is the EXACT dataset used in the paper (670,091 labels)!
#
# Amazon-670K Dataset:
#   - Training samples: 490,449
#   - Test samples: 153,025
#   - Labels: 670,091
#
# Expected training time: ~24-48 hours on 8x H100 GPUs (much larger than 13K!)
# Expected P@1: ~93% (as reported in paper)
#
################################################################################

set -e

# Configuration
WORD2VEC_PATH="embeddings/GoogleNews-vectors-negative300.bin.gz"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/training_amazon670k_w2v_${TIMESTAMP}.log"

# Create log directory
mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "XML-CNN Training: Amazon-670K with Pre-trained Word2Vec"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  - Dataset: Amazon-670K (THE PAPER'S DATASET!)"
echo "  - Training samples: 490,449"
echo "  - Test samples: 153,025"
echo "  - Labels: 670,091"
echo "  - Word2Vec: ${WORD2VEC_PATH}"
echo "  - GPUs: 8x H100 (auto-detected)"
echo "  - Expected duration: 24-48 hours (much larger than 13K!)"
echo "  - Log file: ${LOG_FILE}"
echo ""

# Check if Word2Vec embeddings exist
if [ ! -f "${WORD2VEC_PATH}" ]; then
    echo "❌ ERROR: Word2Vec embeddings not found at ${WORD2VEC_PATH}"
    echo ""
    echo "Please download Word2Vec embeddings first:"
    echo "  bash scripts/download_word2vec.sh"
    echo ""
    echo "Or see WORD2VEC_SETUP.md for manual download instructions."
    exit 1
fi

echo "✓ Word2Vec embeddings found"
echo ""
echo "================================================================================"
echo "Starting Training (foreground with live output)"
echo "================================================================================"
echo ""
echo "Training will run with visible output."
echo "Log file: ${LOG_FILE}"
echo ""
echo "Expected duration: 24-48 hours on 8x H100 GPUs"
echo "Expected P@1 with Word2Vec: ~93% (as reported in paper)"
echo ""
echo "⚠️  WARNING: This dataset is 50x larger than Amazon-13K!"
echo "    Training will take significantly longer."
echo ""
echo "================================================================================"
echo ""

# Activate conda environment and run training (foreground with tee for logging)
source $(conda info --base)/etc/profile.d/conda.sh
conda activate xml-cnn

python train_amazon670k.py \
    --data_dir data/Amazon-670K.raw \
    --word2vec_path ${WORD2VEC_PATH} \
    --max_vocab_size 50000 \
    --min_freq 5 \
    --max_length 500 \
    --embedding_dim 300 \
    --filter_sizes 2 3 4 5 \
    --num_filters 128 \
    --num_pooling_chunks 3 \
    --hidden_dim 512 \
    --dropout 0.5 \
    --batch_size 128 \
    --epochs 20 \
    --lr 0.001 \
    --weight_decay 0.0 \
    --grad_clip 5.0 \
    --early_stopping_patience 3 \
    --device auto \
    --wandb_project xml-cnn-reproduction \
    --wandb_run_name "amazon670k-w2v-${TIMESTAMP}" \
    --num_workers 4 | tee "$LOG_FILE"

echo ""
echo "================================================================================"
echo "Training completed!"
echo "================================================================================"
echo ""
echo "Log file: ${LOG_FILE}"
echo "Model saved in: models_amazon670k/"
echo ""
echo "Check results in W&B dashboard or RESULTS.md"
echo ""

