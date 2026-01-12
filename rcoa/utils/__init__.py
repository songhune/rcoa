"""
Utility Functions
"""

from .metrics import (
    compute_similarity_matrix,
    mean_reciprocal_rank,
    recall_at_k,
    ndcg_at_k,
    spearman_correlation,
    compute_retrieval_metrics,
    evaluate_model,
    print_metrics,
    compare_models
)

__all__ = [
    "compute_similarity_matrix",
    "mean_reciprocal_rank",
    "recall_at_k",
    "ndcg_at_k",
    "spearman_correlation",
    "compute_retrieval_metrics",
    "evaluate_model",
    "print_metrics",
    "compare_models"
]
