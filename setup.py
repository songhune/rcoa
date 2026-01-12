#!/usr/bin/env python3
"""Setup script for R-CoA package."""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
if requirements_file.exists():
    with open(requirements_file) as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]
else:
    requirements = [
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.12.0",
        "peft>=0.4.0",
        "numpy>=1.21.0",
        "pyyaml>=6.0",
    ]

setup(
    name="rcoa",
    version="0.1.0",
    author="R-CoA Contributors",
    author_email="your.email@example.com",
    description="R-CoA: Relation-aware Chain-of-Alignment for Dual-Space Embeddings",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/rcoa",
    packages=find_packages(exclude=["tests", "docs", "examples"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "viz": [
            "matplotlib>=3.5.0",
            "seaborn>=0.12.0",
            "tensorboard>=2.10.0",
        ],
        "full": [
            "wandb>=0.13.0",
            "accelerate>=0.20.0",
            "sentencepiece>=0.1.99",
        ],
    },
    entry_points={
        "console_scripts": [
            "rcoa-train=scripts.train:main",
            "rcoa-eval=scripts.evaluate:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
