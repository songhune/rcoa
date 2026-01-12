#!/bin/bash
# Quick Start Script for R-CoA Training
# This script demonstrates basic training on sample data

set -e

echo "============================================"
echo "R-CoA Quick Start"
echo "============================================"

# Create necessary directories
echo "Creating directories..."
mkdir -p data/splits
mkdir -p checkpoints
mkdir -p logs
mkdir -p results

# Copy sample data (in real usage, replace with your own data)
echo "Setting up sample data..."
cp examples/sample_data.jsonl data/splits/train.jsonl
cp examples/sample_data.jsonl data/splits/val.jsonl
cp examples/sample_data.jsonl data/splits/test.jsonl

echo "Sample data prepared in data/splits/"
echo ""
echo "============================================"
echo "Training Options:"
echo "============================================"
echo ""
echo "1. Single GPU Training (Stage 1 only - quick test):"
echo "   python scripts/train.py \\"
echo "       --config config/example_config.yaml \\"
echo "       --stage 1 \\"
echo "       --output_dir checkpoints/quick_test"
echo ""
echo "2. Full Training (All 3 stages):"
echo "   python scripts/train.py \\"
echo "       --config config/example_config.yaml \\"
echo "       --stage all \\"
echo "       --output_dir checkpoints/full_model"
echo ""
echo "3. Multi-GPU Training (DDP with 3 GPUs):"
echo "   cd scripts/runners/v3"
echo "   NUM_GPUS=3 ./run_rcoa_v3_ddp.sh all"
echo ""
echo "============================================"
echo "Next Steps:"
echo "============================================"
echo "1. Edit config/example_config.yaml to point to your data"
echo "2. Adjust batch_size, learning_rate based on your hardware"
echo "3. Run training with one of the commands above"
echo "4. Evaluate with: python scripts/evaluate.py --checkpoint <path>"
echo ""
echo "For more details, see README.md"
