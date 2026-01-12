#!/usr/bin/env python3
"""
Evaluation Metrics for R-CoA
- MRR (Mean Reciprocal Rank)
- Recall@k
- nDCG (Normalized Discounted Cumulative Gain)
- STS Correlation (Spearman)
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple
from scipy.stats import spearmanr


def compute_similarity_matrix(embeddings1: torch.Tensor, embeddings2: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity matrix between two sets of embeddings

    Args:
        embeddings1: [N, dim]
        embeddings2: [M, dim]

    Returns:
        similarity: [N, M] similarity matrix
    """
    # Normalize
    embeddings1 = F.normalize(embeddings1, p=2, dim=1)
    embeddings2 = F.normalize(embeddings2, p=2, dim=1)

    # Compute cosine similarity
    similarity = torch.matmul(embeddings1, embeddings2.T)

    return similarity


def mean_reciprocal_rank(similarity_matrix: torch.Tensor, relevant_indices: torch.Tensor) -> float:
    """
    Compute Mean Reciprocal Rank (MRR)

    Args:
        similarity_matrix: [N, M] similarity scores
        relevant_indices: [N] indices of relevant items for each query

    Returns:
        mrr: Mean Reciprocal Rank
    """
    # Get ranking (descending order)
    _, sorted_indices = torch.sort(similarity_matrix, dim=1, descending=True)

    # Find rank of relevant item
    ranks = []
    for i, relevant_idx in enumerate(relevant_indices):
        # Find position of relevant item in sorted list
        rank = (sorted_indices[i] == relevant_idx).nonzero(as_tuple=True)[0].item() + 1
        ranks.append(1.0 / rank)

    mrr = np.mean(ranks)
    return mrr


def recall_at_k(similarity_matrix: torch.Tensor, relevant_indices: torch.Tensor, k: int = 5) -> float:
    """
    Compute Recall@k

    Args:
        similarity_matrix: [N, M] similarity scores
        relevant_indices: [N] indices of relevant items
        k: Top-k to consider

    Returns:
        recall: Recall@k
    """
    # Get top-k indices
    _, top_k_indices = torch.topk(similarity_matrix, k=k, dim=1)

    # Check if relevant item is in top-k
    hits = 0
    for i, relevant_idx in enumerate(relevant_indices):
        if relevant_idx in top_k_indices[i]:
            hits += 1

    recall = hits / len(relevant_indices)
    return recall


def ndcg_at_k(similarity_matrix: torch.Tensor, relevant_indices: torch.Tensor, k: int = 10) -> float:
    """
    Compute Normalized Discounted Cumulative Gain (nDCG@k)

    Args:
        similarity_matrix: [N, M] similarity scores
        relevant_indices: [N] indices of relevant items
        k: Top-k to consider

    Returns:
        ndcg: nDCG@k
    """
    # Get ranking
    _, sorted_indices = torch.sort(similarity_matrix, dim=1, descending=True)

    ndcg_scores = []
    for i, relevant_idx in enumerate(relevant_indices):
        # Find position of relevant item
        positions = (sorted_indices[i][:k] == relevant_idx).nonzero(as_tuple=True)

        if len(positions[0]) > 0:
            # Relevant item is in top-k
            position = positions[0].item() + 1  # 1-indexed
            # DCG: relevance / log2(position + 1)
            dcg = 1.0 / np.log2(position + 1)
        else:
            dcg = 0.0

        # IDCG (ideal DCG) - relevant item at position 1
        idcg = 1.0 / np.log2(2)  # log2(1+1)

        # nDCG
        ndcg = dcg / idcg
        ndcg_scores.append(ndcg)

    return np.mean(ndcg_scores)


def spearman_correlation(predicted_scores: np.ndarray, ground_truth_scores: np.ndarray) -> Tuple[float, float]:
    """
    Compute Spearman correlation for STS task

    Args:
        predicted_scores: Predicted similarity scores
        ground_truth_scores: Ground truth similarity scores

    Returns:
        correlation: Spearman correlation coefficient
        p_value: P-value
    """
    correlation, p_value = spearmanr(predicted_scores, ground_truth_scores)
    return correlation, p_value


def compute_retrieval_metrics(
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    relevant_indices: torch.Tensor,
    k_values: List[int] = [1, 5, 10, 20]
) -> Dict[str, float]:
    """
    Compute all retrieval metrics

    Args:
        query_embeddings: [N, dim] query embeddings
        doc_embeddings: [M, dim] document embeddings
        relevant_indices: [N] relevant document indices for each query
        k_values: List of k values for Recall@k and nDCG@k

    Returns:
        metrics: Dictionary of metric name -> value
    """
    # Compute similarity matrix
    similarity_matrix = compute_similarity_matrix(query_embeddings, doc_embeddings)

    metrics = {}

    # MRR
    metrics["MRR"] = mean_reciprocal_rank(similarity_matrix, relevant_indices)

    # Recall@k
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(similarity_matrix, relevant_indices, k=k)

    # nDCG@k
    for k in k_values:
        metrics[f"nDCG@{k}"] = ndcg_at_k(similarity_matrix, relevant_indices, k=k)

    return metrics


def evaluate_model(
    model,
    dataloader,
    device: str = "cuda",
    k_values: List[int] = [1, 5, 10, 20]
) -> Dict[str, float]:
    """
    Evaluate model on a dataset

    Args:
        model: Model to evaluate
        dataloader: DataLoader with (text, positive, negative) samples
        device: Device to run on
        k_values: K values for metrics

    Returns:
        metrics: Dictionary of metrics
    """
    model.eval()

    all_text_embeds = []
    all_positive_embeds = []
    all_negative_embeds = []

    with torch.no_grad():
        for batch in dataloader:
            # Get inputs
            text_input_ids = batch["text_input_ids"].to(device)
            text_attention_mask = batch["text_attention_mask"].to(device)

            positive_input_ids = batch["positive_input_ids"].to(device)
            positive_attention_mask = batch["positive_attention_mask"].to(device)

            negative_input_ids = batch["negative_input_ids"].to(device)
            negative_attention_mask = batch["negative_attention_mask"].to(device)

            # Get embeddings
            text_embeds = model(text_input_ids, text_attention_mask)
            positive_embeds = model(positive_input_ids, positive_attention_mask)
            negative_embeds = model(negative_input_ids, negative_attention_mask)

            all_text_embeds.append(text_embeds.cpu())
            all_positive_embeds.append(positive_embeds.cpu())
            all_negative_embeds.append(negative_embeds.cpu())

    # Concatenate all embeddings
    all_text_embeds = torch.cat(all_text_embeds, dim=0)
    all_positive_embeds = torch.cat(all_positive_embeds, dim=0)
    all_negative_embeds = torch.cat(all_negative_embeds, dim=0)

    # Create document pool (positive + negative)
    doc_embeddings = torch.cat([all_positive_embeds, all_negative_embeds], dim=0)

    # Relevant indices are the positive ones (0 to N-1)
    relevant_indices = torch.arange(len(all_text_embeds))

    # Compute metrics
    metrics = compute_retrieval_metrics(
        all_text_embeds,
        doc_embeddings,
        relevant_indices,
        k_values=k_values
    )

    # Additional metrics: average similarity scores
    pos_sim = F.cosine_similarity(all_text_embeds, all_positive_embeds, dim=1)
    neg_sim = F.cosine_similarity(all_text_embeds, all_negative_embeds, dim=1)

    metrics["Avg_Positive_Sim"] = pos_sim.mean().item()
    metrics["Avg_Negative_Sim"] = neg_sim.mean().item()
    metrics["Sim_Gap"] = (pos_sim - neg_sim).mean().item()

    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics"):
    """Pretty print metrics"""
    print("\n" + "="*70)
    print(f"{title}")
    print("="*70)

    # Group metrics
    retrieval_metrics = {}
    similarity_metrics = {}

    for key, value in metrics.items():
        if key in ["Avg_Positive_Sim", "Avg_Negative_Sim", "Sim_Gap"]:
            similarity_metrics[key] = value
        else:
            retrieval_metrics[key] = value

    # Print retrieval metrics
    if retrieval_metrics:
        print("\nRetrieval Metrics:")
        print("-" * 70)
        for key, value in sorted(retrieval_metrics.items()):
            print(f"  {key:20s}: {value:.4f}")

    # Print similarity metrics
    if similarity_metrics:
        print("\nSimilarity Metrics:")
        print("-" * 70)
        for key, value in sorted(similarity_metrics.items()):
            print(f"  {key:20s}: {value:.4f}")

    print("="*70)


def compare_models(results: Dict[str, Dict[str, float]]):
    """
    Compare multiple model results

    Args:
        results: Dict of model_name -> metrics
    """
    print("\n" + "="*100)
    print("Model Comparison")
    print("="*100)

    # Get all metric keys
    all_keys = set()
    for metrics in results.values():
        all_keys.update(metrics.keys())
    all_keys = sorted(all_keys)

    # Print header
    models = list(results.keys())
    header = f"{'Metric':<20s}"
    for model in models:
        header += f" | {model:>15s}"
    header += f" | {'Best':<15s}"
    print(header)
    print("-" * 100)

    # Print each metric
    for key in all_keys:
        row = f"{key:<20s}"
        values = []

        for model in models:
            value = results[model].get(key, 0.0)
            values.append(value)
            row += f" | {value:>15.4f}"

        # Find best model for this metric
        best_idx = np.argmax(values)
        best_model = models[best_idx]
        row += f" | {best_model:<15s}"

        print(row)

    print("="*100)


if __name__ == "__main__":
    # Test metrics
    print("Testing Metrics")
    print("="*70)

    # Create dummy data
    N = 10  # queries
    M = 20  # documents
    dim = 128

    query_embeds = torch.randn(N, dim)
    doc_embeds = torch.randn(M, dim)

    # Relevant indices (first N documents are relevant)
    relevant_indices = torch.arange(N)

    # Compute metrics
    metrics = compute_retrieval_metrics(query_embeds, doc_embeds, relevant_indices)

    # Print metrics
    print_metrics(metrics)

    # Test comparison
    print("\nTesting Model Comparison")
    print("="*70)

    model1_metrics = {"MRR": 0.75, "Recall@5": 0.85, "nDCG@10": 0.80}
    model2_metrics = {"MRR": 0.70, "Recall@5": 0.90, "nDCG@10": 0.75}
    model3_metrics = {"MRR": 0.80, "Recall@5": 0.82, "nDCG@10": 0.85}

    results = {
        "Vanilla": model1_metrics,
        "BiEncoder": model2_metrics,
        "R-CoA": model3_metrics
    }

    compare_models(results)

    print("\n✓ Metrics testing complete!")


# ============================================================================
# Additional Metrics for Comprehensive Evaluation
# ============================================================================

def silhouette_score_from_embeddings(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute silhouette score for clustering quality

    Args:
        embeddings: [N, dim] embeddings
        labels: [N] cluster labels

    Returns:
        silhouette_score: -1 to 1 (higher is better)
    """
    from sklearn.metrics import silhouette_score
    return silhouette_score(embeddings, labels)


def triplet_distance(
    head_emb: torch.Tensor,
    relation_emb: torch.Tensor,
    tail_emb: torch.Tensor,
    norm: int = 2
) -> torch.Tensor:
    """
    Compute TransE distance: ||h + r - t||

    Args:
        head_emb: [batch_size, dim] head entity embeddings
        relation_emb: [batch_size, dim] relation embeddings
        tail_emb: [batch_size, dim] tail entity embeddings
        norm: L-norm (1 or 2)

    Returns:
        distance: [batch_size] distances
    """
    return torch.norm(head_emb + relation_emb - tail_emb, p=norm, dim=-1)


def alignment_gap(parallel_sim: torch.Tensor, random_sim: torch.Tensor) -> float:
    """
    Compute alignment gap for cross-lingual evaluation

    Args:
        parallel_sim: [N] similarities for parallel (correct) pairs
        random_sim: [M] similarities for random (incorrect) pairs

    Returns:
        gap: Mean parallel similarity - Mean random similarity
    """
    return parallel_sim.mean().item() - random_sim.mean().item()


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Compute Pearson correlation coefficient

    Args:
        x: First variable
        y: Second variable

    Returns:
        correlation: Pearson r
        p_value: P-value for testing non-correlation
    """
    from scipy.stats import pearsonr
    return pearsonr(x, y)


def compute_active_forgetting(baseline_perf: float, final_perf: float) -> Dict[str, float]:
    """
    Compute Active Forgetting (AF) metric

    AF = (baseline_perf - final_perf) / baseline_perf * 100%

    Negative AF = improvement (good)
    Positive AF = forgetting (bad)

    Args:
        baseline_perf: Performance before fine-tuning
        final_perf: Performance after fine-tuning

    Returns:
        Dictionary with AF score and interpretation
    """
    af_score = (baseline_perf - final_perf) / baseline_perf * 100

    if af_score < -5:
        interpretation = "Significant improvement"
    elif af_score < 0:
        interpretation = "Slight improvement"
    elif af_score < 5:
        interpretation = "Minimal forgetting"
    elif af_score < 15:
        interpretation = "Moderate forgetting"
    else:
        interpretation = "Severe forgetting"

    return {
        'af_score': af_score,
        'baseline_perf': baseline_perf,
        'final_perf': final_perf,
        'interpretation': interpretation
    }


def compute_backward_transfer(stage_performances: List[float]) -> Dict[str, float]:
    """
    Compute Backward Transfer (BWT) metric

    BWT measures how learning new tasks affects previous tasks

    Args:
        stage_performances: List of performances [stage1, stage2, stage3, ...]

    Returns:
        Dictionary with BWT score
    """
    if len(stage_performances) < 2:
        return {'bwt': 0.0, 'num_stages': len(stage_performances)}

    # BWT = final_perf - initial_perf
    bwt = stage_performances[-1] - stage_performances[0]

    # Per-stage transfer
    transfers = []
    for i in range(1, len(stage_performances)):
        transfers.append(stage_performances[i] - stage_performances[i-1])

    return {
        'bwt': bwt,
        'num_stages': len(stage_performances),
        'per_stage_transfer': transfers,
        'mean_transfer': np.mean(transfers)
    }


def compute_forward_transfer(baseline_perf: float, final_perf: float) -> float:
    """
    Compute Forward Transfer (FWT) metric

    FWT = final_perf - baseline_perf

    Args:
        baseline_perf: Random/untrained baseline
        final_perf: Final performance

    Returns:
        fwt: Forward transfer score
    """
    return final_perf - baseline_perf
