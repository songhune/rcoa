#!/bin/bash
# DDP Training for KG-Only Ablation
set -e

STAGE=${1:-2}
NUM_GPUS=${NUM_GPUS:-2}
CONFIG="config/models/rcoa_v3_kg_only.yaml"

echo "============================================"
echo "R-CoA v3 KG-Only Ablation"
echo "============================================"
echo "Stage: $STAGE"
echo "GPUs: $NUM_GPUS (GPU 5-6)"
echo "Config: $CONFIG"
echo "============================================"

mkdir -p logs

CUDA_VISIBLE_DEVICES=5,6 torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29502 \
    scripts/train.py \
    --config $CONFIG \
    --stage $STAGE \
    2>&1 | tee logs/kg_only_stage${STAGE}.log

echo "✓ KG-only training complete!"
