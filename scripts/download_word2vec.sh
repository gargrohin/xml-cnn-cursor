#!/bin/bash
#
# Download Google's pre-trained Word2Vec embeddings (300-dim)
# These are the embeddings used in the XML-CNN paper
#

set -e  # Exit on error

EMBEDDINGS_DIR="embeddings"
WORD2VEC_FILE="GoogleNews-vectors-negative300.bin.gz"
WORD2VEC_URL="https://s3.amazonaws.com/dl4j-distribution/GoogleNews-vectors-negative300.bin.gz"

echo "================================================================================"
echo "Downloading Google News Word2Vec Embeddings (300-dim)"
echo "================================================================================"
echo ""
echo "This will download ~1.5GB of pre-trained word embeddings."
echo "These are the embeddings used in the XML-CNN paper."
echo ""

# Create embeddings directory
mkdir -p "$EMBEDDINGS_DIR"
cd "$EMBEDDINGS_DIR"

# Check if file already exists
if [ -f "$WORD2VEC_FILE" ]; then
    echo "✓ $WORD2VEC_FILE already exists"
    echo ""
    echo "Location: $(pwd)/$WORD2VEC_FILE"
    echo ""
    echo "To use with training, add this flag:"
    echo "  --word2vec_path embeddings/$WORD2VEC_FILE"
    exit 0
fi

echo "Downloading from: $WORD2VEC_URL"
echo "Destination: $(pwd)/$WORD2VEC_FILE"
echo ""

# Download using wget or curl
if command -v wget &> /dev/null; then
    wget -O "$WORD2VEC_FILE" "$WORD2VEC_URL"
elif command -v curl &> /dev/null; then
    curl -L -o "$WORD2VEC_FILE" "$WORD2VEC_URL"
else
    echo "ERROR: Neither wget nor curl is available."
    echo "Please install one of them or download manually from:"
    echo "  https://drive.google.com/file/d/0B7XkCwpI5KDYNlNUTTlSS21pQmM/edit"
    exit 1
fi

echo ""
echo "✓ Download complete!"
echo ""
echo "File size: $(du -h "$WORD2VEC_FILE" | cut -f1)"
echo ""
echo "To use with training, add this flag:"
echo "  --word2vec_path embeddings/$WORD2VEC_FILE"
echo ""
echo "Example:"
echo "  python train_amazon.py --word2vec_path embeddings/$WORD2VEC_FILE"


