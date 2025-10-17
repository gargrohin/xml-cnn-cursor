#!/bin/bash
#
# Final Training Script: XML-CNN on AmazonCat-13K with Word2Vec
# Paper-compliant setup with pre-trained embeddings
#

set -e

# Configuration
WORD2VEC_PATH="embeddings/GoogleNews-vectors-negative300.bin.gz"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/training_w2v_${TIMESTAMP}.log"

# Create logs directory
mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "XML-CNN Training: AmazonCat-13K with Pre-trained Word2Vec"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  - Word2Vec: ${WORD2VEC_PATH}"
echo "  - GPUs: 8x H100 (auto-detected)"
echo "  - Expected duration: ~5 hours"
echo "  - Log file: ${LOG_FILE}"
echo ""

# Check Word2Vec embeddings exist
if [ ! -f "$WORD2VEC_PATH" ]; then
    echo "❌ ERROR: Word2Vec embeddings not found at: $WORD2VEC_PATH"
    echo ""
    echo "Please download them first:"
    echo "  bash scripts/download_word2vec.sh"
    echo ""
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
echo "Expected duration: ~5 hours on 8x H100 GPUs"
echo "Expected P@1 with Word2Vec: ~93%+ (previous without: 91.88%)"
echo ""
echo "================================================================================"
echo ""

# Activate conda environment and run training (foreground with tee for logging)
source $(conda info --base)/etc/profile.d/conda.sh
conda activate xml-cnn

python train_amazon.py \
    --data_dir data/AmazonCat-13K.raw \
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
    --num_workers 4 | tee "$LOG_FILE"

echo ""
echo "================================================================================"
echo "Training completed!"
echo "================================================================================"

