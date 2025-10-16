#!/bin/bash
#
# Train XML-CNN with pre-trained Word2Vec embeddings (as per paper)
# Run in background with nohup
#

set -e  # Exit on error

# Configuration
CONDA_ENV="xml-cnn"
WORD2VEC_PATH="embeddings/GoogleNews-vectors-negative300.bin.gz"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/training_w2v_${TIMESTAMP}.log"
PID_FILE="logs/training_pid.txt"

# Check if embeddings exist
if [ ! -f "$WORD2VEC_PATH" ]; then
    echo "❌ ERROR: Word2Vec embeddings not found at: $WORD2VEC_PATH"
    echo ""
    echo "Please download them first:"
    echo "  bash scripts/download_word2vec.sh"
    echo ""
    echo "Or manually download from:"
    echo "  https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit"
    exit 1
fi

echo "================================================================================"
echo "XML-CNN Training with Pre-trained Word2Vec Embeddings"
echo "================================================================================"
echo ""
echo "This training run will use pre-trained Word2Vec embeddings as specified in the paper."
echo ""
echo "Configuration:"
echo "  - Dataset: AmazonCat-13K"
echo "  - Embeddings: $WORD2VEC_PATH"
echo "  - Device: Auto-detect (8x H100 expected)"
echo "  - Batch size: 128"
echo "  - Epochs: 20"
echo "  - Log file: $LOG_FILE"
echo ""
echo "Starting training in background..."
echo ""

# Create logs directory
mkdir -p logs

# Activate conda environment and run training
nohup bash -c "
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate $CONDA_ENV
    
    python train_amazon.py \
        --data_dir data/AmazonCat-13K.raw \
        --word2vec_path $WORD2VEC_PATH \
        --batch_size 128 \
        --epochs 20 \
        --device auto \
        --save_dir models_amazon_w2v_8xH100 \
        --wandb_project xml-cnn-reproduction \
        --wandb_run_name amazoncat13k-w2v-8xH100-full-${TIMESTAMP}
" > "$LOG_FILE" 2>&1 &

# Save PID
echo $! > "$PID_FILE"

echo "✓ Training started in background"
echo ""
echo "  PID: $(cat $PID_FILE)"
echo "  Log: $LOG_FILE"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_FILE"
echo "  bash scripts/run_training_monitor.sh"
echo ""
echo "Stop training:"
echo "  kill \$(cat $PID_FILE)"
echo ""
echo "The training will automatically start a monitoring script in 10 seconds..."
sleep 10
bash scripts/run_training_monitor.sh &


