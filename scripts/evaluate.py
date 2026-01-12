#!/usr/bin/env python3
"""
Comprehensive checkpoint evaluation: collapse metrics + retrieval metrics
Outputs results to CSV for easy tracking and comparison
"""

import torch
import sys
import json
import argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from rcoa.models.rcoa_v3 import create_rcoa_v3_model


def evaluate_pretrained(model_name='FacebookAI/xlm-roberta-large', num_samples=100):
    """Evaluate pretrained baseline (step 0)"""

    print('\nLoading pretrained model...')
    model = AutoModel.from_pretrained(model_name)
    model = model.cuda()
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load test data
    with open('data/splits/test_fast.jsonl', 'r') as f:
        test_data = [json.loads(line) for line in f][:num_samples]

    # Compute embeddings
    batch_size = 16
    all_cn_embs = []
    all_kr_embs = []

    for i in range(0, len(test_data), batch_size):
        batch = test_data[i:i+batch_size]

        cn_texts = [item['text'] for item in batch]
        kr_texts = [item['positive'] for item in batch]

        cn_inputs = tokenizer(cn_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')
        kr_inputs = tokenizer(kr_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')

        with torch.no_grad():
            cn_outputs = model(**cn_inputs)
            kr_outputs = model(**kr_inputs)

            # Use [CLS] token and normalize
            cn_emb = F.normalize(cn_outputs.last_hidden_state[:, 0, :], p=2, dim=1)
            kr_emb = F.normalize(kr_outputs.last_hidden_state[:, 0, :], p=2, dim=1)

        all_cn_embs.append(cn_emb.cpu())
        all_kr_embs.append(kr_emb.cpu())

    all_cn_embs = torch.cat(all_cn_embs, dim=0)
    all_kr_embs = torch.cat(all_kr_embs, dim=0)

    return compute_metrics(all_cn_embs, all_kr_embs)


def evaluate_checkpoint(checkpoint_path, num_samples=100):
    """Evaluate R-CoA checkpoint"""

    print(f'\nLoading checkpoint: {checkpoint_path}')
    model = create_rcoa_v3_model(base_model_name='FacebookAI/xlm-roberta-large')
    checkpoint = torch.load(f'{checkpoint_path}/pytorch_model.bin', map_location='cpu')
    model.load_state_dict(checkpoint, strict=False)
    model = model.cuda()
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    # Load test data
    with open('data/splits/test_fast.jsonl', 'r') as f:
        test_data = [json.loads(line) for line in f][:num_samples]

    # Compute embeddings
    batch_size = 16
    all_cn_embs = []
    all_kr_embs = []

    for i in range(0, len(test_data), batch_size):
        batch = test_data[i:i+batch_size]

        cn_texts = [item['text'] for item in batch]
        kr_texts = [item['positive'] for item in batch]

        cn_inputs = tokenizer(cn_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')
        kr_inputs = tokenizer(kr_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')

        with torch.no_grad():
            cn_emb = model.get_anchor_embedding(cn_inputs['input_ids'], cn_inputs['attention_mask'])
            kr_emb = model.get_anchor_embedding(kr_inputs['input_ids'], kr_inputs['attention_mask'])

        all_cn_embs.append(cn_emb.cpu())
        all_kr_embs.append(kr_emb.cpu())

    all_cn_embs = torch.cat(all_cn_embs, dim=0)
    all_kr_embs = torch.cat(all_kr_embs, dim=0)

    return compute_metrics(all_cn_embs, all_kr_embs)


def compute_metrics(cn_embs, kr_embs):
    """Compute all collapse + retrieval metrics"""

    metrics = {}

    # === Retrieval Metrics ===

    # Compute similarity matrix
    sim_matrix = torch.matmul(cn_embs, kr_embs.t())  # [N, N]

    # For each query (CN), find rank of correct answer (KR with same index)
    ranks = []
    for i in range(len(cn_embs)):
        # Get similarities for this query
        sims = sim_matrix[i]
        # Correct answer is at index i
        correct_sim = sims[i]
        # Count how many have higher similarity
        rank = (sims > correct_sim).sum().item() + 1
        ranks.append(rank)

    # Recall@K
    metrics['recall@1'] = sum(r <= 1 for r in ranks) / len(ranks)
    metrics['recall@5'] = sum(r <= 5 for r in ranks) / len(ranks)
    metrics['recall@10'] = sum(r <= 10 for r in ranks) / len(ranks)

    # MRR
    metrics['mrr'] = sum(1.0 / r for r in ranks) / len(ranks)

    # Mean rank
    metrics['mean_rank'] = sum(ranks) / len(ranks)

    # === Collapse Metrics ===

    # Positive similarity
    pos_sims = []
    for i in range(len(cn_embs)):
        sim = torch.cosine_similarity(cn_embs[i:i+1], kr_embs[i:i+1], dim=1).item()
        pos_sims.append(sim)
    metrics['pos_sim_mean'] = sum(pos_sims) / len(pos_sims)
    metrics['pos_sim_std'] = (sum((s - metrics['pos_sim_mean'])**2 for s in pos_sims) / len(pos_sims)) ** 0.5

    # Within-language similarity (CN-CN)
    cn_pairwise_sims = []
    for i in range(len(cn_embs)):
        for j in range(i+1, len(cn_embs)):
            sim = torch.cosine_similarity(cn_embs[i:i+1], cn_embs[j:j+1], dim=1).item()
            cn_pairwise_sims.append(sim)
    metrics['within_cn_mean'] = sum(cn_pairwise_sims) / len(cn_pairwise_sims)

    # Within-language similarity (KR-KR)
    kr_pairwise_sims = []
    for i in range(len(kr_embs)):
        for j in range(i+1, len(kr_embs)):
            sim = torch.cosine_similarity(kr_embs[i:i+1], kr_embs[j:j+1], dim=1).item()
            kr_pairwise_sims.append(sim)
    metrics['within_kr_mean'] = sum(kr_pairwise_sims) / len(kr_pairwise_sims)

    # Negative cross-lingual
    neg_cross_sims = []
    for i in range(len(cn_embs)):
        for j in range(len(kr_embs)):
            if i != j:
                sim = torch.cosine_similarity(cn_embs[i:i+1], kr_embs[j:j+1], dim=1).item()
                neg_cross_sims.append(sim)
    metrics['neg_cross_mean'] = sum(neg_cross_sims) / len(neg_cross_sims)

    # Separation
    metrics['separation'] = metrics['pos_sim_mean'] - metrics['neg_cross_mean']

    # Anisotropy
    cn_mean_vec = cn_embs.mean(dim=0)
    kr_mean_vec = kr_embs.mean(dim=0)
    metrics['cn_anisotropy'] = torch.norm(cn_mean_vec).item()
    metrics['kr_anisotropy'] = torch.norm(kr_mean_vec).item()

    # Eigenvalue concentration
    cn_centered = cn_embs - cn_mean_vec
    kr_centered = kr_embs - kr_mean_vec
    cn_cov = torch.matmul(cn_centered.t(), cn_centered) / len(cn_embs)
    kr_cov = torch.matmul(kr_centered.t(), kr_centered) / len(kr_embs)

    cn_eigenvalues = torch.linalg.eigvalsh(cn_cov)
    kr_eigenvalues = torch.linalg.eigvalsh(kr_cov)

    metrics['cn_top5_ratio'] = (cn_eigenvalues[-5:].sum() / cn_eigenvalues.sum()).item()
    metrics['kr_top5_ratio'] = (kr_eigenvalues[-5:].sum() / kr_eigenvalues.sum()).item()

    # Embedding dim
    metrics['embedding_dim'] = cn_embs.shape[1]

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Checkpoint path (if None, evaluates pretrained)')
    parser.add_argument('--experiment', type=str, required=True,
                       help='Experiment name (e.g., baseline, anticollapse)')
    parser.add_argument('--steps', type=int, required=True,
                       help='Number of training steps')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='Number of test samples')
    parser.add_argument('--output', type=str, default='results/checkpoint_evaluation.csv',
                       help='Output CSV file')
    args = parser.parse_args()

    print('='*70)
    print('Checkpoint Evaluation')
    print('='*70)
    print(f'Experiment: {args.experiment}')
    print(f'Steps: {args.steps}')
    print(f'Checkpoint: {args.checkpoint or "pretrained"}')
    print(f'Samples: {args.num_samples}')
    print('='*70)

    # Evaluate
    if args.checkpoint is None:
        metrics = evaluate_pretrained(num_samples=args.num_samples)
    else:
        metrics = evaluate_checkpoint(args.checkpoint, num_samples=args.num_samples)

    # Add metadata
    metrics['experiment'] = args.experiment
    metrics['steps'] = args.steps
    metrics['checkpoint'] = args.checkpoint or 'pretrained'

    # Print summary
    print('\n' + '='*70)
    print('RESULTS')
    print('='*70)
    print(f'\nRetrieval Metrics:')
    print(f'  Recall@1:  {metrics["recall@1"]:.4f}')
    print(f'  Recall@5:  {metrics["recall@5"]:.4f}')
    print(f'  Recall@10: {metrics["recall@10"]:.4f}')
    print(f'  MRR:       {metrics["mrr"]:.4f}')
    print(f'  Mean Rank: {metrics["mean_rank"]:.2f}')

    print(f'\nCollapse Metrics:')
    print(f'  Separation:     {metrics["separation"]:.4f}')
    print(f'  Within-CN:      {metrics["within_cn_mean"]:.4f}')
    print(f'  Within-KR:      {metrics["within_kr_mean"]:.4f}')
    print(f'  CN anisotropy:  {metrics["cn_anisotropy"]:.4f}')
    print(f'  KR anisotropy:  {metrics["kr_anisotropy"]:.4f}')
    print(f'  CN top-5 ratio: {metrics["cn_top5_ratio"]:.4f}')
    print(f'  KR top-5 ratio: {metrics["kr_top5_ratio"]:.4f}')

    # Save to CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if file exists
    import csv
    file_exists = output_path.exists()

    # Define column order
    fieldnames = [
        'experiment', 'steps', 'checkpoint',
        'recall@1', 'recall@5', 'recall@10', 'mrr', 'mean_rank',
        'separation', 'pos_sim_mean', 'pos_sim_std',
        'within_cn_mean', 'within_kr_mean', 'neg_cross_mean',
        'cn_anisotropy', 'kr_anisotropy',
        'cn_top5_ratio', 'kr_top5_ratio',
        'embedding_dim'
    ]

    with open(output_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(metrics)

    print(f'\n✓ Results appended to: {output_path}')
    print('='*70)


if __name__ == '__main__':
    main()
