# R-CoA: Relation-aware Chain-of-Alignment

**Dual-Space Embedding for Classical Literature Understanding**

R-CoA (Relation-aware Chain-of-Alignment) is a novel embedding model architecture that combines cross-lingual semantic alignment with knowledge graph-based relational reasoning. Originally designed for Korean and Chinese classical literature, R-CoA can be adapted to any domain requiring both semantic understanding and structured knowledge representation.

## Key Features

- **Dual Embedding Spaces**: Separate anchor head (cross-lingual alignment) and KG head (relational reasoning)
- **True TransE Relations**: Implements h + r ≈ t for knowledge graph triplets
- **Multi-hop Reasoning**: Relation-aware attention for reasoning through knowledge chains
- **Flexible Architecture**: Frozen encoder with optional LoRA fine-tuning
- **Staged Training**: Three-stage training pipeline for stable convergence

## Architecture

```
XLM-RoBERTa (frozen/LoRA)
    ↓
┌───────────┬────────────┐
│           │            │
Anchor Head  KG Head   (separate!)
  (256-dim)  (256-dim)
    │           │
 InfoNCE     TransE
    │           │
    └─────┬─────┘
          │
     Concat (512-dim)
          ↓
    Downstream tasks
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/rcoa.git
cd rcoa

# Install dependencies
pip install -r requirements.txt
```

### Data Format

Your training data should be in JSONL format with the following structure:

```jsonl
{
  "anchor": "text in language A",
  "positive": "similar text in language B or same language",
  "metadata": {
    "category": "category_name",
    "year": 1234,
    "source": "source_name"
  }
}
```

For knowledge graph triplets (optional, for Stage 2 training):

```jsonl
{
  "head": "entity text",
  "relation": "HAS_CATEGORY",
  "tail": "category_name"
}
```

See [examples/sample_data.jsonl](examples/sample_data.jsonl) for complete examples.

### Training

#### Basic Training (Single GPU)

```bash
python scripts/train.py \
    --config config/example_config.yaml \
    --stage all \
    --output_dir checkpoints/my_model
```

#### Multi-GPU Training (DDP)

```bash
# Train all stages with 3 GPUs
cd scripts/runners/v3
NUM_GPUS=3 ./run_rcoa_v3_ddp.sh all

# Train specific stages
./run_anchor_only_ddp.sh  # Stage 1: Anchor head
./run_kg_only_ddp.sh      # Stage 2: KG head
./run_rcoa_v3_ddp.sh 3    # Stage 3: Joint fine-tuning
```

#### Staged Training Pipeline

R-CoA uses a three-stage training approach:

1. **Stage 1: Anchor Head Pre-training** (2-3 epochs)
   - InfoNCE loss for cross-lingual/cross-domain alignment
   - Freeze KG head

2. **Stage 2: KG Head Training** (2-3 epochs)
   - TransE loss for relational reasoning
   - Load and freeze pre-trained anchor head

3. **Stage 3: Joint Fine-tuning** (1-2 epochs)
   - Both losses with reduced learning rate
   - Fine-tune both heads together

### Evaluation

```bash
# Evaluate a checkpoint
python scripts/evaluate.py \
    --checkpoint checkpoints/my_model/stage_3_final \
    --test_data data/test.jsonl \
    --output results/evaluation.json

# Check for representation collapse
python scripts/diagnosis/check_collapse.py \
    --checkpoint checkpoints/my_model/stage_3_final
```

## Configuration

Edit [config/example_config.yaml](config/example_config.yaml) to customize your training:

### Essential Parameters

```yaml
# Data paths
data:
  train_path: "data/train.jsonl"     # Your training data
  val_path: "data/val.jsonl"         # Your validation data
  test_path: "data/test.jsonl"       # Your test data

# Model architecture
model:
  base_model: "FacebookAI/xlm-roberta-large"  # Base encoder
  projection_dim: 256                          # Embedding dimension per head
  freeze_encoder: true                         # Freeze base model
  use_lora: true                              # Use LoRA for encoder

# Training
training:
  batch_size: 32
  learning_rate: 2e-5
  num_epochs: 3
  warmup_ratio: 0.1
```

### Advanced Parameters

```yaml
# Loss weights
loss_weights:
  infonce: 1.0          # Cross-lingual alignment loss
  transe: 1.0           # Knowledge graph triplet loss
  multihop: 0.1         # Multi-hop consistency loss (optional)

# Anti-collapse mechanisms
anti_collapse:
  enable: true
  separation_loss_weight: 0.1
  diversity_loss_weight: 0.01
```

See [config/README.md](config/README.md) for detailed parameter explanations.

## Project Structure

```
rcoa/
├── rcoa/                    # Core library
│   ├── models/             # Model architectures
│   │   └── rcoa_v3.py     # Main R-CoA v3 model
│   ├── utils/              # Utilities and metrics
│   │   └── metrics.py
│   ├── evaluation/         # Evaluation modules
│   └── data/               # Data loading utilities
├── scripts/                # Executable scripts
│   ├── train.py           # Main training script
│   ├── evaluate.py        # Evaluation script
│   ├── runners/           # Multi-GPU launchers
│   ├── diagnosis/         # Model diagnosis tools
│   └── evaluation/        # Advanced evaluation
├── config/                 # Configuration files
│   ├── example_config.yaml
│   └── rcoa_v3_improved.yaml
├── examples/               # Example data and guides
│   ├── sample_data.jsonl
│   └── quick_start.sh
└── docs/                   # Documentation
```

## Advanced Usage

### Custom Data Preparation

See [examples/data_preparation_guide.md](examples/data_preparation_guide.md) for detailed instructions on preparing your own dataset.

### Model Diagnosis

```bash
# Check representation collapse
python scripts/diagnosis/check_collapse.py \
    --checkpoint checkpoints/my_model/stage_2_kg

# Measure loss components
python scripts/diagnosis/measure_loss_components.py \
    --checkpoint checkpoints/my_model/stage_3_final \
    --data data/val.jsonl
```

### Hyperparameter Tuning

Key hyperparameters to tune:

1. **Learning Rate**: Start with 2e-5, reduce for Stage 3 (5e-6)
2. **Loss Weights**: Balance InfoNCE and TransE based on your use case
3. **Projection Dim**: 256 works well, increase to 512 for larger datasets
4. **LoRA Rank**: Default r=8, increase to 16 for more capacity

## Results

### Original Results (Korean-Chinese Classical Literature)

| Model | Recall@1 | Recall@5 | MRR | Separation |
|-------|----------|----------|-----|------------|
| **R-CoA (4M ACCN)** | **69.6%** | **82.8%** | **0.755** | **0.714** |
| XLM-RoBERTa-large | 1.2% | 5.6% | 0.040 | 0.001 |

- 58× improvement in Recall@1
- 793× better embedding separation
- Training time: 4.2 hours on 8× H100 GPUs

## Citation

```bibtex
@article{rcoa2025,
  title={R-CoA: Relation-aware Chain-of-Alignment for Classical Literature Understanding},
  author={Your Name},
  journal={arXiv preprint},
  year={2025}
}
```

## License

[To be determined]

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce `batch_size` in config
2. **Representation Collapse**: Enable anti-collapse mechanisms or reduce learning rate
3. **Slow Convergence**: Increase warmup ratio or adjust loss weights

For more issues, see [docs/troubleshooting.md](docs/troubleshooting.md) or open an issue on GitHub.

## Contact

For questions or collaborations, please open an issue or contact [your.email@example.com].

## Acknowledgments

Built with:
- [Transformers](https://github.com/huggingface/transformers) by Hugging Face
- [PyTorch](https://pytorch.org/)
- [PEFT](https://github.com/huggingface/peft) for LoRA implementation
