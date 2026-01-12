#!/bin/bash
# DDP Training Launcher for R-CoA v3
# Usage: NUM_GPUS=3 ./run_rcoa_v3_ddp.sh [stage]

set -e

STAGE=${1:-all}
NUM_GPUS=${NUM_GPUS:-3}
CONFIG="config/example_config.yaml"

echo "============================================"
echo "R-CoA v3 DDP Training"
echo "============================================"
echo "Stage: $STAGE"
echo "GPUs: $NUM_GPUS"
echo "Config: $CONFIG"
echo "============================================"

# Create logs directory
mkdir -p logs

# Run with accelerate/torchrun
CUDA_VISIBLE_DEVICES=0,1,2 torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    scripts/train.py \
    --config $CONFIG \
    --stage $STAGE \
    2>&1 | tee logs/rcoa_v3_stage${STAGE}_ddp.log

echo "✓ Training complete!"
