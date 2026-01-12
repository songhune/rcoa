# Installation Guide

## Prerequisites

- Python 3.8 or higher
- CUDA 11.0+ (for GPU training)
- 16GB+ RAM (32GB+ recommended)
- GPU with 12GB+ VRAM (24GB+ for large batches)

## Quick Install

```bash
# Clone the repository
git clone https://github.com/yourusername/rcoa.git
cd rcoa

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Install from Source

If you want to modify the core library:

```bash
# Install in development mode
pip install -e .
```

## Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import transformers; print('Transformers:', transformers.__version__)"
python -c "from rcoa.models.rcoa_v3 import RCoAv3Model; print('R-CoA imported successfully')"
```

## GPU Setup

### Check CUDA

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -c "import torch; print('CUDA version:', torch.version.cuda)"
```

### Multi-GPU Setup

For distributed training with multiple GPUs:

```bash
# Check number of GPUs
python -c "import torch; print('GPUs:', torch.cuda.device_count())"

# Test DDP
python -m torch.distributed.launch --nproc_per_node=2 scripts/train.py --config config/example_config.yaml
```

## Optional Dependencies

### For Better Performance

```bash
# APEX for mixed precision (optional)
git clone https://github.com/NVIDIA/apex
cd apex
pip install -v --disable-pip-version-check --no-cache-dir --global-option="--cpp_ext" --global-option="--cuda_ext" ./

# Flash Attention (optional, for faster attention)
pip install flash-attn
```

### For Visualization

```bash
pip install tensorboard
pip install wandb  # For experiment tracking
```

## Common Issues

### CUDA Out of Memory

If you get OOM errors during installation:

```bash
# Install with CPU-only PyTorch first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Then install other dependencies
pip install -r requirements.txt
```

### Transformers Version Conflict

```bash
# Force reinstall transformers
pip install --force-reinstall transformers>=4.30.0
```

### Import Error: No module named 'rcoa'

Make sure you're in the project directory and Python can find the module:

```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/rcoa"
```

Or install in development mode:

```bash
pip install -e .
```

## Testing Installation

Run a quick test:

```bash
# Generate sample data
bash examples/quick_start.sh

# Test training (will run for a few steps)
python scripts/train.py \
    --config config/example_config.yaml \
    --stage 1 \
    --max_steps 10 \
    --output_dir checkpoints/test
```

## Platform-Specific Notes

### Linux

Recommended. Most stable for deep learning.

### macOS

```bash
# For M1/M2 Macs, use MPS backend
pip install torch torchvision torchaudio
```

Note: Some features may not work on macOS (e.g., distributed training).

### Windows

```bash
# Use conda for easier CUDA setup
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

## Docker Setup (Optional)

```dockerfile
FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

WORKDIR /workspace
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["bash"]
```

Build and run:

```bash
docker build -t rcoa .
docker run --gpus all -it rcoa
```

## Next Steps

After installation:

1. Check [examples/quick_start.sh](examples/quick_start.sh) for a quick tutorial
2. Read [examples/data_format_guide.md](examples/data_format_guide.md) to prepare your data
3. Edit [config/example_config.yaml](config/example_config.yaml) for your use case
4. Start training with `python scripts/train.py`

## Getting Help

- Check [README.md](README.md) for usage examples
- See [config/README.md](config/README.md) for configuration details
- Open an issue on GitHub for bugs or questions
