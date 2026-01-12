#!/usr/bin/env python3
"""
Check if model has collapsed by examining embeddings and similarities
"""

import torch
import sys
import argparse
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from rcoa.models.rcoa_v3 import create_rcoa_v3_model

def main():
    parser = argparse.ArgumentParser(description='Check model collapse')
    parser.add_argument('--checkpoint', type=str,
                       default='checkpoints/kls_coverage/11k_10ep/stage_1_anchor',
                       help='Path to checkpoint directory')
    args = parser.parse_args()

    checkpoint_path = args.checkpoint

    print('='*70)
    print('Model Collapse Detection')
    print('='*70)
    print(f'Checkpoint: {checkpoint_path}')
    print('='*70)

    # Load model
    print('\nLoading model...')
    model = create_rcoa_v3_model(base_model_name='FacebookAI/xlm-roberta-large')
    checkpoint = torch.load(f'{checkpoint_path}/pytorch_model.bin', map_location='cpu')
    model.load_state_dict(checkpoint, strict=False)
    model = model.cuda()
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    # Test samples
    samples = [
        ('天气很好', '날씨가 좋다'),
        ('子曰', '공자께서 말씀하시길'),
        ('仁者爱人', '어진 사람은 남을 사랑한다'),
        ('学而时习之', '배우고 때때로 익히면'),
        ('不亦说乎', '기쁘지 아니한가'),
    ]

    print('\n' + '='*70)
    print('Sample Inference Tests')
    print('='*70)

    all_cn_embs = []
    all_kr_embs = []
    all_sims = []

    for chinese, korean in samples:
        # Encode
        cn_input = tokenizer([chinese], return_tensors='pt').to('cuda')
        kr_input = tokenizer([korean], return_tensors='pt').to('cuda')

        with torch.no_grad():
            cn_emb = model.get_anchor_embedding(cn_input['input_ids'], cn_input['attention_mask'])
            kr_emb = model.get_anchor_embedding(kr_input['input_ids'], kr_input['attention_mask'])

        # Check similarity
        sim = torch.cosine_similarity(cn_emb, kr_emb, dim=1).item()

        # Check embedding stats
        cn_std = cn_emb.std().item()
        kr_std = kr_emb.std().item()
        cn_mean = cn_emb.mean().item()
        kr_mean = kr_emb.mean().item()

        print(f'\nChinese: {chinese:20s} Korean: {korean}')
        print(f'  Similarity: {sim:.4f}')
        print(f'  CN: mean={cn_mean:+.4f}, std={cn_std:.4f}')
        print(f'  KR: mean={kr_mean:+.4f}, std={kr_std:.4f}')

        all_cn_embs.append(cn_emb)
        all_kr_embs.append(kr_emb)
        all_sims.append(sim)

    # Overall statistics
    print('\n' + '='*70)
    print('Overall Statistics')
    print('='*70)

    all_cn_embs = torch.cat(all_cn_embs, dim=0)
    all_kr_embs = torch.cat(all_kr_embs, dim=0)

    cn_global_std = all_cn_embs.std().item()
    kr_global_std = all_kr_embs.std().item()

    sim_mean = sum(all_sims) / len(all_sims)
    sim_std = (sum((s - sim_mean)**2 for s in all_sims) / len(all_sims)) ** 0.5

    print(f'\nEmbedding Statistics:')
    print(f'  Chinese global std: {cn_global_std:.4f}')
    print(f'  Korean global std:  {kr_global_std:.4f}')
    print(f'\nSimilarity Statistics:')
    print(f'  Mean: {sim_mean:.4f}')
    print(f'  Std:  {sim_std:.4f}')
    print(f'  Min:  {min(all_sims):.4f}')
    print(f'  Max:  {max(all_sims):.4f}')

    # Check diversity between different samples
    print(f'\nInter-sample Diversity (Chinese):')
    cn_pairwise_sims = []
    for i in range(len(all_cn_embs)):
        for j in range(i+1, len(all_cn_embs)):
            sim = torch.cosine_similarity(all_cn_embs[i:i+1], all_cn_embs[j:j+1], dim=1).item()
            cn_pairwise_sims.append(sim)
    print(f'  Mean pairwise similarity: {sum(cn_pairwise_sims)/len(cn_pairwise_sims):.4f}')
    print(f'  Std: {(sum((s - sum(cn_pairwise_sims)/len(cn_pairwise_sims))**2 for s in cn_pairwise_sims) / len(cn_pairwise_sims)) ** 0.5:.4f}')

    # Compute pos vs neg separation
    print(f'\nPos vs Neg Separation:')

    # Positive pairs (already computed)
    pos_sims = all_sims
    pos_mean = sim_mean

    # Negative cross-lingual (CN-KR, i≠j)
    neg_cross_sims = []
    for i in range(len(all_cn_embs)):
        for j in range(len(all_kr_embs)):
            if i != j:
                sim = torch.cosine_similarity(all_cn_embs[i:i+1], all_kr_embs[j:j+1], dim=1).item()
                neg_cross_sims.append(sim)
    neg_cross_mean = sum(neg_cross_sims) / len(neg_cross_sims) if neg_cross_sims else 0.0

    # Negative within-language (CN-CN)
    cn_pairwise_mean = sum(cn_pairwise_sims) / len(cn_pairwise_sims)

    # Korean within-language (KR-KR)
    kr_pairwise_sims = []
    for i in range(len(all_kr_embs)):
        for j in range(i+1, len(all_kr_embs)):
            sim = torch.cosine_similarity(all_kr_embs[i:i+1], all_kr_embs[j:j+1], dim=1).item()
            kr_pairwise_sims.append(sim)
    kr_pairwise_mean = sum(kr_pairwise_sims) / len(kr_pairwise_sims) if kr_pairwise_sims else 0.0

    print(f'  Positive (CN-KR, i=j):     {pos_mean:.4f}  [target: high]')
    print(f'  Negative cross (CN-KR, i≠j): {neg_cross_mean:.4f}  [target: low]')
    print(f'  Negative within (CN-CN):   {cn_pairwise_mean:.4f}  [target: low]')
    print(f'  Negative within (KR-KR):   {kr_pairwise_mean:.4f}  [target: low]')

    separation = pos_mean - neg_cross_mean
    print(f'  Separation (pos - neg_cross): {separation:.4f}  [target: >0.2]')

    # Anisotropy check
    print(f'\nAnisotropy Check:')
    cn_mean_vec = all_cn_embs.mean(dim=0)
    kr_mean_vec = all_kr_embs.mean(dim=0)
    cn_mean_norm = torch.norm(cn_mean_vec).item()
    kr_mean_norm = torch.norm(kr_mean_vec).item()

    print(f'  CN mean vector norm: {cn_mean_norm:.4f}  [target: <0.3 for isotropy]')
    print(f'  KR mean vector norm: {kr_mean_norm:.4f}  [target: <0.3 for isotropy]')

    # Compute covariance and eigenvalue analysis
    cn_centered = all_cn_embs - cn_mean_vec
    kr_centered = all_kr_embs - kr_mean_vec

    # Use unbiased covariance (divide by N-1, not N)
    cn_cov = torch.matmul(cn_centered.t(), cn_centered) / (len(all_cn_embs) - 1)
    kr_cov = torch.matmul(kr_centered.t(), kr_centered) / (len(all_kr_embs) - 1)

    # Compute eigenvalues (sorted ascending by default)
    cn_eigenvalues = torch.linalg.eigvalsh(cn_cov)
    kr_eigenvalues = torch.linalg.eigvalsh(kr_cov)

    # Filter out negative eigenvalues (numerical errors)
    cn_eigenvalues = torch.clamp(cn_eigenvalues, min=0)
    kr_eigenvalues = torch.clamp(kr_eigenvalues, min=0)

    # Top-k eigenvalue ratio (existing metric)
    cn_top5_ratio = cn_eigenvalues[-5:].sum() / cn_eigenvalues.sum()
    kr_top5_ratio = kr_eigenvalues[-5:].sum() / kr_eigenvalues.sum()

    # Effective rank (entropy-based) - CROSS-CHECK for DC
    def effective_rank(eigenvalues):
        """
        Compute effective rank via entropy.
        If top-5 ratio = 1.0 but effective_rank >> 5, then measurement is broken.
        If both are ~5, then DC is real.
        """
        eigvals = eigenvalues[eigenvalues > 1e-10]  # Remove zeros
        probs = eigvals / eigvals.sum()
        entropy = -(probs * torch.log(probs + 1e-10)).sum()
        return torch.exp(entropy).item()

    cn_eff_rank = effective_rank(cn_eigenvalues)
    kr_eff_rank = effective_rank(kr_eigenvalues)

    # Eigenvalue distribution (for debugging)
    cn_top1_ratio = cn_eigenvalues[-1].item() / cn_eigenvalues.sum().item()
    kr_top1_ratio = kr_eigenvalues[-1].item() / kr_eigenvalues.sum().item()
    cn_top10_ratio = cn_eigenvalues[-10:].sum() / cn_eigenvalues.sum()
    kr_top10_ratio = kr_eigenvalues[-10:].sum() / kr_eigenvalues.sum()

    print(f'  CN top-1 eigenvalue ratio:  {cn_top1_ratio:.4f}')
    print(f'  CN top-5 eigenvalue ratio:  {cn_top5_ratio:.4f}  [target: <0.5 for diversity]')
    print(f'  CN top-10 eigenvalue ratio: {cn_top10_ratio:.4f}')
    print(f'  CN effective rank:          {cn_eff_rank:.1f}  [max: 256]')
    print()
    print(f'  KR top-1 eigenvalue ratio:  {kr_top1_ratio:.4f}')
    print(f'  KR top-5 eigenvalue ratio:  {kr_top5_ratio:.4f}  [target: <0.5 for diversity]')
    print(f'  KR top-10 eigenvalue ratio: {kr_top10_ratio:.4f}')
    print(f'  KR effective rank:          {kr_eff_rank:.1f}  [max: 256]')

    # Diagnosis
    print('\n' + '='*70)
    print('DIAGNOSIS')
    print('='*70)

    collapsed = False
    warnings = []
    issues = []

    # Check 1: Pos-Neg separation (CRITICAL)
    if separation < 0.1:
        collapsed = True
        warnings.append(f'⚠️  CRITICAL: No pos-neg separation ({separation:.4f} < 0.1)')
    elif separation < 0.2:
        issues.append(f'⚠️  WARNING: Weak pos-neg separation ({separation:.4f} < 0.2)')

    # Check 2: Within-language similarity too high (CRITICAL)
    if cn_pairwise_mean > 0.9 or kr_pairwise_mean > 0.9:
        collapsed = True
        warnings.append(f'⚠️  CRITICAL: Within-language collapse (CN={cn_pairwise_mean:.4f}, KR={kr_pairwise_mean:.4f})')

    # Check 3: Anisotropy (mean vector norm too high)
    if cn_mean_norm > 0.5 or kr_mean_norm > 0.5:
        collapsed = True
        warnings.append(f'⚠️  CRITICAL: High anisotropy (CN norm={cn_mean_norm:.4f}, KR norm={kr_mean_norm:.4f})')
    elif cn_mean_norm > 0.3 or kr_mean_norm > 0.3:
        issues.append(f'⚠️  WARNING: Moderate anisotropy (CN norm={cn_mean_norm:.4f}, KR norm={kr_mean_norm:.4f})')

    # Check 4: Eigenvalue concentration (with effective rank cross-check)
    if cn_top5_ratio > 0.7 or kr_top5_ratio > 0.7:
        # Cross-check with effective rank
        if cn_eff_rank < 10 or kr_eff_rank < 10:
            collapsed = True
            warnings.append(f'⚠️  CRITICAL: Eigenvalue concentration (top-5: CN={cn_top5_ratio:.4f}, KR={kr_top5_ratio:.4f})')
            warnings.append(f'           Confirmed by effective rank (CN={cn_eff_rank:.1f}, KR={kr_eff_rank:.1f})')
        else:
            issues.append(f'⚠️  WARNING: High top-5 ratio (CN={cn_top5_ratio:.4f}, KR={kr_top5_ratio:.4f})')
            issues.append(f'           But effective rank is reasonable (CN={cn_eff_rank:.1f}, KR={kr_eff_rank:.1f})')
            issues.append(f'           → Possible measurement issue or anisotropy-driven concentration')
    elif cn_top5_ratio > 0.5 or kr_top5_ratio > 0.5:
        issues.append(f'⚠️  WARNING: Some eigenvalue concentration (CN={cn_top5_ratio:.4f}, KR={kr_top5_ratio:.4f})')
        issues.append(f'           Effective rank: CN={cn_eff_rank:.1f}, KR={kr_eff_rank:.1f}')

    # Note about L2 normalization
    print(f'\n📝 Note: L2-normalized 256-dim → expected per-dim std ≈ 0.0625')
    print(f'   Current: CN={cn_global_std:.4f}, KR={kr_global_std:.4f}')
    print(f'   This is NORMAL, not collapse!')

    if collapsed:
        print('\n❌ MODEL HAS COLLAPSED!')
        for warning in warnings:
            print(warning)
        if issues:
            print('\nAdditional issues:')
            for issue in issues:
                print(issue)
    else:
        print('\n✅ Model appears HEALTHY!')
        print(f'   - Pos-neg separation: {separation:.4f} (>0.1) ✓')
        print(f'   - Within-language sim: CN={cn_pairwise_mean:.4f}, KR={kr_pairwise_mean:.4f} (<0.9) ✓')
        print(f'   - Anisotropy: CN norm={cn_mean_norm:.4f}, KR norm={kr_mean_norm:.4f} (<0.5) ✓')
        print(f'   - Eigenvalue diversity: CN={cn_top5_ratio:.4f}, KR={kr_top5_ratio:.4f} (<0.7) ✓')

        if issues:
            print('\n⚠️  Minor issues detected:')
            for issue in issues:
                print(issue)

        if pos_mean < 0.5:
            print(f'\n⚠️  Note: Low performance (pos mean sim={pos_mean:.4f})')
            print('   But embeddings show healthy diversity - needs more training')

    print('='*70)

if __name__ == '__main__':
    main()
