"""
Comprehensive Evaluation Framework for R-CoA v3

This package provides three evaluation axes:
1. AF/BWT Metrics (Catastrophic Forgetting Analysis)
2. Factuality & Provenance (4 aspects)
3. Correlation Analysis (3 types)
"""

from .syntactic_analyzer import SyntacticPatternAnalyzer
from .forgetting_metrics import ForgettingEvaluator
from .factuality_metrics import FactualityEvaluator
from .correlation_analysis import CorrelationAnalyzer

__all__ = [
    'SyntacticPatternAnalyzer',
    'ForgettingEvaluator',
    'FactualityEvaluator',
    'CorrelationAnalyzer',
]
