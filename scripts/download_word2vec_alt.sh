#!/bin/bash
#
# Alternative methods to download Google News Word2Vec embeddings (300-dim)
#

set -e

EMBEDDINGS_DIR="embeddings"
WORD2VEC_FILE="GoogleNews-vectors-negative300.bin.gz"

echo "================================================================================"
echo "Google News Word2Vec Embeddings - Alternative Download Methods"
echo "================================================================================"
echo ""

mkdir -p "$EMBEDDINGS_DIR"

# Method 1: Try direct download from archive.org mirror
echo "Method 1: Trying archive.org mirror..."
echo ""
cd "$EMBEDDINGS_DIR"

ARCHIVE_URL="https://archive.org/download/google-news-word2vec-300/GoogleNews-vectors-negative300.bin.gz"

if command -v wget &> /dev/null; then
    echo "Using wget to download (~1.5GB)..."
    wget -c "$ARCHIVE_URL" -O "$WORD2VEC_FILE" || {
        echo "Method 1 failed. Trying alternative..."
    }
elif command -v curl &> /dev/null; then
    echo "Using curl to download (~1.5GB)..."
    curl -L -C - -o "$WORD2VEC_FILE" "$ARCHIVE_URL" || {
        echo "Method 1 failed. Trying alternative..."
    }
fi

# Check if download succeeded
if [ -f "$WORD2VEC_FILE" ] && [ -s "$WORD2VEC_FILE" ]; then
    echo ""
    echo "✓ Download successful!"
    echo ""
    echo "File: $(pwd)/$WORD2VEC_FILE"
    echo "Size: $(du -h "$WORD2VEC_FILE" | cut -f1)"
    echo ""
    echo "To use with training:"
    echo "  python train_amazon.py --word2vec_path embeddings/$WORD2VEC_FILE"
    exit 0
fi

echo ""
echo "================================================================================"
echo "Automatic download failed. Please use one of these manual methods:"
echo "================================================================================"
echo ""
echo "Method 2: Download from Kaggle"
echo "  1. Go to: https://www.kaggle.com/datasets/leadbest/googlenewsvectorsnegative300"
echo "  2. Download GoogleNews-vectors-negative300.bin.gz"
echo "  3. Move to: $(pwd)/"
echo ""
echo "Method 3: Download using gdown (Google Drive)"
echo "  pip install gdown"
echo "  gdown 0B7XkCwpI5KDYNlNUTTlSS21pQmM -O embeddings/GoogleNews-vectors-negative300.bin.gz"
echo ""
echo "Method 4: Use pre-trained from Hugging Face"
echo "  (Coming soon - alternative implementation)"
echo ""
echo "After downloading, verify the file:"
echo "  ls -lh embeddings/$WORD2VEC_FILE"
echo ""


