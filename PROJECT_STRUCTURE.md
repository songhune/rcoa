# Project Structure

```
rcoa/
├── README.md                    # Main documentation
├── LICENSE                      # MIT License
├── INSTALL.md                   # Installation guide
├── setup.py                     # Package setup
├── requirements.txt             # Dependencies
├── .gitignore                   # Git ignore rules
│
├── rcoa/                        # Core library (Python package)
│   ├── __init__.py
│   ├── models/                  # Model architectures
│   │   ├── __init__.py
│   │   ├── rcoa_v3.py          # Main R-CoA v3 model
│   │   └── models.py           # Utility models
│   ├── utils/                   # Utilities
│   │   ├── __init__.py
│   │   └── metrics.py          # Evaluation metrics
│   ├── evaluation/              # Evaluation modules
│   │   ├── __init__.py
│   │   ├── forgetting_metrics.py
│   │   ├── factuality_metrics.py
│   │   ├── correlation_analysis.py
│   │   └── syntactic_analyzer.py
│   └── data/                    # Data loading utilities
│       └── c3_dataloader.py
│
├── scripts/                     # Executable scripts
│   ├── train.py                # Main training script
│   ├── evaluate.py             # Main evaluation script
│   ├── runners/                # Multi-GPU launchers
│   │   └── v3/
│   │       ├── run_rcoa_v3_ddp.sh     # Full training
│   │       ├── run_anchor_only_ddp.sh  # Stage 1 only
│   │       └── run_kg_only_ddp.sh      # Stage 2 only
│   ├── diagnosis/              # Model diagnosis tools
│   │   ├── check_collapse.py
│   │   ├── measure_loss_components.py
│   │   └── compare_kls_experiments.py
│   └── evaluation/             # Advanced evaluation
│       └── evaluate_kls_checkpoint.py
│
├── config/                      # Configuration files
│   ├── README.md               # Config guide
│   ├── example_config.yaml     # Main template
│   └── rcoa_v3_improved.yaml   # Advanced config
│
├── examples/                    # Examples and guides
│   ├── sample_data.jsonl       # Sample training data
│   ├── quick_start.sh          # Quick start script
│   └── data_format_guide.md    # Data format documentation
│
├── docs/                        # Documentation
│   └── ARCHITECTURE.md         # Architecture details
│
├── data/                        # Data directory (gitignored)
│   └── splits/
│       ├── train.jsonl
│       ├── val.jsonl
│       └── test.jsonl
│
├── checkpoints/                 # Model checkpoints (gitignored)
│   └── my_model/
│       ├── stage_1_anchor/
│       ├── stage_2_kg/
│       └── stage_3_final/
│
├── logs/                        # Training logs (gitignored)
│   └── rcoa_v3_*.log
│
└── results/                     # Evaluation results (gitignored)
    └── my_model/
        └── evaluation.json
```

## Key Files

### Core Implementation

- `rcoa/models/rcoa_v3.py` - Main model architecture (1000+ lines)
  - `RCoAv3Model` class
  - `infonce_loss()`, `transe_loss()` functions
  - `RelationAttention` for multi-hop reasoning

### Training & Evaluation

- `scripts/train.py` - Training script with 3-stage pipeline
- `scripts/evaluate.py` - Evaluation with retrieval metrics
- `scripts/runners/v3/run_rcoa_v3_ddp.sh` - Multi-GPU launcher

### Configuration

- `config/example_config.yaml` - Template with detailed comments
- `config/README.md` - Configuration guide

### Documentation

- `README.md` - Quick start and usage
- `INSTALL.md` - Installation instructions
- `examples/data_format_guide.md` - Data preparation guide
- `docs/ARCHITECTURE.md` - Technical architecture details

## Import Structure

When using R-CoA as a library:

```python
# Import model
from rcoa.models.rcoa_v3 import RCoAv3Model, create_rcoa_v3_model

# Import losses
from rcoa.models.rcoa_v3 import infonce_loss, transe_loss

# Import metrics
from rcoa.utils.metrics import compute_retrieval_metrics

# Import evaluation
from rcoa.evaluation.forgetting_metrics import compute_forgetting
```

## Data Flow

1. **Input**: JSONL files with text pairs
2. **Training**: `scripts/train.py` → Model checkpoints
3. **Evaluation**: `scripts/evaluate.py` → Metrics JSON
4. **Diagnosis**: `scripts/diagnosis/check_collapse.py` → Analysis

## Typical Workflow

1. Prepare data in `data/splits/`
2. Edit `config/example_config.yaml`
3. Run `python scripts/train.py --config config/example_config.yaml --stage all`
4. Evaluate with `python scripts/evaluate.py --checkpoint checkpoints/my_model/stage_3_final`
5. Check collapse with `python scripts/diagnosis/check_collapse.py`

## Extending the Project

### Add New Model Component

1. Create `rcoa/models/my_component.py`
2. Import in `rcoa/models/__init__.py`
3. Integrate in `rcoa/models/rcoa_v3.py`

### Add New Evaluation Metric

1. Create function in `rcoa/utils/metrics.py`
2. Use in `scripts/evaluate.py`

### Add New Loss Function

1. Add to `rcoa/models/rcoa_v3.py`
2. Integrate in training loop in `scripts/train.py`

## Notes

- All paths in configs are relative to project root
- Checkpoints use PyTorch `.bin` format
- Data files should be JSONL (JSON Lines)
- Logs are in plain text with timestamps
