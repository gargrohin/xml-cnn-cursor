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
PID_FILE="${LOG_DIR}/training_pid.txt"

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
echo "Starting training in background..."
echo ""

# Activate conda environment and run training
nohup bash -c "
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
    --lr_schedule 10 15 \
    --lr_decay 0.5 \
    --grad_clip 5.0 \
    --early_stopping_patience 3 \
    --device auto \
    --seed 42 \
    --num_workers 4
" > "$LOG_FILE" 2>&1 &

# Save PID
TRAIN_PID=$!
echo $TRAIN_PID > "$PID_FILE"

echo "✓ Training started!"
echo ""
echo "Process ID: $TRAIN_PID"
echo "Log file:   $LOG_FILE"
echo ""
echo "================================================================================"
echo "Monitor Progress:"
echo "================================================================================"
echo ""
echo "  # Live monitoring (filtered for key metrics):"
echo "    bash scripts/run_training_monitor.sh"
echo ""
echo "  # Full logs:"
echo "    tail -f $LOG_FILE"
echo ""
echo "  # Check status:"
echo "    ps -p $TRAIN_PID"
echo ""
echo "  # Stop training:"
echo "    kill $TRAIN_PID"
echo ""
echo "  # W&B Dashboard:"
echo "    Check your W&B run (link will appear in logs)"
echo ""
echo "================================================================================"
echo ""
echo "Expected Results (based on previous run WITHOUT Word2Vec):"
echo "  - Previous P@1: 91.88%"
echo "  - Expected P@1 WITH Word2Vec: ~93%+ (should match or exceed paper)"
echo ""
echo "Training will take approximately 5 hours on 8x H100 GPUs."
echo "The model will automatically save the best checkpoint based on validation loss."
echo ""

