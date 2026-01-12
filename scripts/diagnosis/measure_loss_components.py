#!/usr/bin/env python3
"""
Measure individual loss components from a trained checkpoint
"""

import torch
import sys
from pathlib import Path
from transformers import AutoTokenizer
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
from rcoa.models.rcoa_v3 import create_rcoa_v3_model

def measure_components(checkpoint_path, num_samples=100):
    """Measure loss components on test samples"""

    print('='*70)
    print('Loss Component Analysis')
    print('='*70)
    print(f'Checkpoint: {checkpoint_path}')
    print(f'Samples: {num_samples}')
    print('='*70)

    # Load model
    print('\nLoading model...')
    model = create_rcoa_v3_model(base_model_name='FacebookAI/xlm-roberta-large')
    checkpoint = torch.load(f'{checkpoint_path}/pytorch_model.bin', map_location='cpu')
    model.load_state_dict(checkpoint, strict=False)
    model = model.cuda()
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    # Load test data
    print('Loading test data...')
    import json
    with open('data/splits/test_fast.jsonl', 'r') as f:
        test_data = [json.loads(line) for line in f][:num_samples]

    # Compute embeddings in batches
    batch_size = 16
    all_cn_embs = []
    all_kr_embs = []

    print(f'Computing embeddings for {len(test_data)} samples...')
    for i in range(0, len(test_data), batch_size):
        batch = test_data[i:i+batch_size]

        cn_texts = [item['text'] for item in batch]
        kr_texts = [item['positive'] for item in batch]

        cn_inputs = tokenizer(cn_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')
        kr_inputs = tokenizer(kr_texts, return_tensors='pt', padding=True, truncation=True, max_length=128).to('cuda')

        with torch.no_grad():
            cn_emb = model.get_anchor_embedding(cn_inputs['input_ids'], cn_inputs['attention_mask'])
            kr_emb = model.get_anchor_embedding(kr_inputs['input_ids'], kr_inputs['attention_mask'])

        all_cn_embs.append(cn_emb)
        all_kr_embs.append(kr_emb)

    anchor = torch.cat(all_cn_embs, dim=0)
    positive = torch.cat(all_kr_embs, dim=0)

    print(f'Anchor shape: {anchor.shape}')
    print(f'Positive shape: {positive.shape}')

    # === COMPUTE ALL LOSS COMPONENTS ===

    print('\n' + '='*70)
    print('Loss Components (averaged over all samples)')
    print('='*70)

    # Pre-norm diversity
    std_anchor_prenorm = anchor.std(dim=0).mean()
    std_positive_prenorm = positive.std(dim=0).mean()
    diversity_penalty = (-torch.log(std_anchor_prenorm + 1e-6) - torch.log(std_positive_prenorm + 1e-6)).item()

    # Norm floor
    anchor_norms = torch.norm(anchor, p=2, dim=1)
    positive_norms = torch.norm(positive, p=2, dim=1)
    norm_floor = (F.relu(0.5 - anchor_norms).mean() + F.relu(0.5 - positive_norms).mean()).item()

    # Normalize
    anchor_norm = F.normalize(anchor, p=2, dim=1)
    positive_norm = F.normalize(positive, p=2, dim=1)

    # InfoNCE
    temperature = 0.1
    similarity = torch.matmul(anchor_norm, positive_norm.t()) / temperature
    labels = torch.arange(len(anchor), device=anchor.device)
    infonce = F.cross_entropy(similarity, labels).item()

    # μ penalty
    anchor_mean = anchor_norm.mean(dim=0)
    positive_mean = positive_norm.mean(dim=0)
    mu_penalty = (anchor_mean.pow(2).sum() + positive_mean.pow(2).sum()).item()

    # Covariance penalty (PRE-NORM version - matches training code)
    def cov_offdiag_penalty_prenorm(z):
        """
        Penalize off-diagonal covariance on PRE-NORM embeddings
        This matches the training code in lib/models/rcoa_v3.py
        """
        # Center
        z = z - z.mean(dim=0, keepdim=True)

        # Per-dim standardization
        z = z / (z.std(dim=0, keepdim=True) + 1e-4)

        # Covariance
        cov = torch.matmul(z.t(), z) / (z.size(0) - 1)

        # Off-diagonal
        off_diag = cov - torch.diag(torch.diag(cov))

        # Dimension scaling (CRITICAL for making gradient meaningful)
        d = z.size(1)
        return off_diag.pow(2).mean() * d

    # Apply on PRE-NORM embeddings (before normalization at line 86-87)
    cov_penalty = (cov_offdiag_penalty_prenorm(anchor) + cov_offdiag_penalty_prenorm(positive)).item()

    # Print results
    print(f'\n📊 Raw Values:')
    print(f'  InfoNCE:           {infonce:.4f}')
    print(f'  Diversity penalty: {diversity_penalty:.4f}')
    print(f'  μ penalty:         {mu_penalty:.4f}')
    print(f'  Cov penalty:       {cov_penalty:.6f}')
    print(f'  Norm floor:        {norm_floor:.6f}')

    # Weighted contributions (default weights)
    diversity_weight = 0.05
    mu_weight = 0.5
    cov_weight = 0.1
    norm_weight = 0.01

    div_contrib = diversity_weight * diversity_penalty
    mu_contrib = mu_weight * mu_penalty
    cov_contrib = cov_weight * cov_penalty
    norm_contrib = norm_weight * norm_floor

    total_reg = div_contrib + mu_contrib + cov_contrib + norm_contrib
    total_loss = infonce + total_reg

    print(f'\n📊 Weighted Contributions (with default weights):')
    print(f'  InfoNCE:                {infonce:.4f} (100.0%)')
    print(f'  Diversity (λ=0.05):     {div_contrib:.4f} ({100*div_contrib/infonce:.1f}%)')
    print(f'  μ penalty (λ=0.5):      {mu_contrib:.4f} ({100*mu_contrib/infonce:.1f}%)')
    print(f'  Cov penalty (λ=0.1):    {cov_contrib:.6f} ({100*cov_contrib/infonce:.2f}%)')
    print(f'  Norm floor (λ=0.01):    {norm_contrib:.6f} ({100*norm_contrib/infonce:.2f}%)')
    print(f'  ---')
    print(f'  Total regularization:   {total_reg:.4f} ({100*total_reg/infonce:.1f}%)')
    print(f'  Total loss:             {total_loss:.4f}')

    print(f'\n💡 Analysis:')
    if cov_contrib < 0.001:
        print(f'  ⚠️  Cov penalty contribution is near zero ({cov_contrib:.6f})')
        print(f'      This explains why eigenvalue concentration is not improving!')
        print(f'      Recommendation: Increase cov_weight to 1.0-10.0')
    elif cov_contrib / infonce < 0.01:
        print(f'  ⚠️  Cov penalty is <1% of InfoNCE ({100*cov_contrib/infonce:.2f}%)')
        print(f'      Too weak to significantly affect dimensional collapse')
        print(f'      Recommendation: Increase cov_weight to 0.5-1.0')
    else:
        print(f'  ✅ Cov penalty has reasonable magnitude ({100*cov_contrib/infonce:.1f}% of InfoNCE)')

    if mu_contrib / infonce > 0.1:
        print(f'  ✅ μ penalty is strong ({100*mu_contrib/infonce:.1f}% of InfoNCE)')
    else:
        print(f'  ⚠️  μ penalty might be too weak ({100*mu_contrib/infonce:.1f}% of InfoNCE)')

    print('='*70)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                       default='checkpoints/kls_coverage/11k_50ep_anticollapse/stage_1_anchor')
    parser.add_argument('--num_samples', type=int, default=100)
    args = parser.parse_args()

    measure_components(args.checkpoint, args.num_samples)
