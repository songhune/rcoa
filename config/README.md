# Configuration Guide

This directory contains configuration files for R-CoA training.

## Quick Start

1. Copy the example config:
   ```bash
   cp example_config.yaml my_config.yaml
   ```

2. Edit the data paths:
   ```yaml
   data:
     train_path: data/splits/train.jsonl  # Your training data
     val_path: data/splits/val.jsonl      # Your validation data
     test_path: data/splits/test.jsonl    # Your test data
   ```

3. Adjust batch size based on your GPU:
   ```yaml
   training:
     batch_size: 32  # Reduce to 16 or 8 if OOM
   ```

## Configuration Files

- `example_config.yaml` - Main template with detailed comments
- `rcoa_v3_improved.yaml` - Advanced configuration with all features

## Key Parameters

### Model Architecture

- `projection_dim`: Dimension of each embedding head (default: 256)
  - Each head outputs 256-dim
  - Concatenated representation is 512-dim
  - Increase to 512 for larger datasets

- `freeze_encoder`: Whether to freeze base model (default: true)
  - True: More stable, faster training
  - False: Better performance, slower training

- `use_lora`: Use LoRA for encoder fine-tuning (default: true)
  - Reduces memory usage
  - Maintains most of the performance

### Training

- `stage1_epochs`: Anchor head pre-training (default: 3)
  - Focus on cross-lingual alignment
  - More epochs if you have diverse data

- `stage2_epochs`: KG head training (default: 3)
  - Focus on relational reasoning
  - May converge quickly, use early stopping

- `stage3_epochs`: Joint fine-tuning (default: 2)
  - Small learning rate
  - Prevent forgetting from previous stages

### Loss Weights

- `lambda_infonce`: InfoNCE loss weight (default: 1.0)
  - Increase if cross-lingual alignment is priority

- `lambda_transe`: TransE loss weight (default: 1.0)
  - Increase if relational reasoning is priority

- `lambda_multihop`: Multi-hop reasoning (default: 0.1)
  - Optional, for complex reasoning chains

### Hyperparameter Tuning Tips

1. **Start with defaults** in `example_config.yaml`
2. **Monitor training logs** for loss values
3. **Adjust loss weights** if one dominates
4. **Reduce learning rate** if training is unstable
5. **Enable anti-collapse** if separation metric drops

## Common Issues

### Out of Memory (OOM)

Reduce memory usage:
```yaml
training:
  batch_size: 16  # Reduce from 32
  gradient_accumulation_steps: 2  # Increase to maintain effective batch size
```

Or enable gradient checkpointing:
```yaml
advanced:
  gradient_checkpointing: true
```

### Representation Collapse

Enable anti-collapse mechanisms:
```yaml
anti_collapse:
  enable: true
  separation_loss_weight: 0.1
```

### Slow Convergence

Increase warmup:
```yaml
training:
  warmup_ratio: 0.2  # Increase from 0.1
```

## Validation

After training, validate your configuration:

```bash
python scripts/diagnosis/check_collapse.py \
    --checkpoint checkpoints/my_model/stage_3_final
```

This checks:
- Embedding separation
- Representation diversity
- Loss component balance
