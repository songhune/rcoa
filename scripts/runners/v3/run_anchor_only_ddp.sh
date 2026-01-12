#!/bin/bash
# DDP Training for Anchor-Only Ablation
set -e

STAGE=${1:-1}
NUM_GPUS=${NUM_GPUS:-2}
CONFIG="config/models/rcoa_v3_anchor_only.yaml"

echo "============================================"
echo "R-CoA v3 Anchor-Only Ablation"
echo "============================================"
echo "Stage: $STAGE"
echo "GPUs: $NUM_GPUS (GPU 3-4)"
echo "Config: $CONFIG"
echo "============================================"

mkdir -p logs

CUDA_VISIBLE_DEVICES=3,4 torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29501 \
    scripts/train.py \
    --config $CONFIG \
    --stage $STAGE \
    2>&1 | tee logs/anchor_only_stage${STAGE}.log

echo "✓ Anchor-only training complete!"
