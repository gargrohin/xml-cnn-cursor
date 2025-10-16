#!/bin/bash
#
# Dry run to test Word2Vec embedding loading before full training
#

set -e  # Exit on error

WORD2VEC_PATH="embeddings/GoogleNews-vectors-negative300.bin.gz"

echo "================================================================================"
echo "XML-CNN Dry Run with Word2Vec Embeddings"
echo "================================================================================"
echo ""

# Check if embeddings exist
if [ ! -f "$WORD2VEC_PATH" ]; then
    echo "⚠️  Word2Vec embeddings not found at: $WORD2VEC_PATH"
    echo ""
    echo "Running dry run WITHOUT Word2Vec (using random initialization)"
    echo "To test with Word2Vec, first download it:"
    echo "  bash scripts/download_word2vec.sh"
    echo ""
    
    # Run without Word2Vec
    python train_amazon.py \
        --data_dir data/AmazonCat-13K.raw \
        --test_mode \
        --test_samples 1000 \
        --epochs 2 \
        --batch_size 32 \
        --device auto \
        --no_wandb
else
    echo "✓ Word2Vec embeddings found!"
    echo ""
    echo "Testing configuration:"
    echo "  - Samples: 1000 train, 200 test"
    echo "  - Epochs: 2"
    echo "  - Batch size: 32"
    echo "  - Word2Vec: $WORD2VEC_PATH"
    echo ""
    
    # Run with Word2Vec
    python train_amazon.py \
        --data_dir data/AmazonCat-13K.raw \
        --word2vec_path "$WORD2VEC_PATH" \
        --test_mode \
        --test_samples 1000 \
        --epochs 2 \
        --batch_size 32 \
        --device auto \
        --no_wandb
fi

echo ""
echo "================================================================================"
echo "Dry run complete!"
echo "================================================================================"
echo ""
echo "If everything worked, you can now run full training:"
echo "  bash scripts/train_with_word2vec.sh"


