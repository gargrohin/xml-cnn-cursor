#!/bin/bash
#
# Script to monitor the training progress in real-time
# Use this after starting training with run_training_background.sh
#

# Find the most recent log file
LOG_FILE=$(ls -t logs/training_*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "❌ No training log files found!"
    echo "Make sure training has been started with: ./run_training_background.sh"
    exit 1
fi

echo "=========================================="
echo "XML-CNN Training Monitor"
echo "=========================================="
echo "Monitoring log file: $LOG_FILE"
echo ""
echo "Commands:"
echo "  Ctrl+C: Stop monitoring (training continues)"
echo "  q: Quit monitoring"
echo ""
echo "=========================================="
echo ""

# Follow the log file in real-time with color highlighting
tail -f "$LOG_FILE" | grep --line-buffered -E "Epoch|Train Loss|Val Loss|P@|NDCG|Learning Rate|best|ERROR|Traceback|^=" --color=always


