#!/usr/bin/env python3
"""
Compare KLS Experiments: Analyze step-count effect on Korean data

Compares:
- KLS 11K @ 10ep (860 steps) - Baseline
- KLS 11K @ 50ep (4,300 steps) - Extended
- KLS 11K @ 100ep (8,600 steps) - Step-matched with ACCN

Generates comparison tables and analysis
"""

import json
import sys
from pathlib import Path
from datetime import datetime

def load_results(result_path):
    """Load evaluation results from JSON"""
    result_file = Path(result_path) / "benchmark_results.json"
    if not result_file.exists():
        return None

    with open(result_file, 'r') as f:
        return json.load(f)

def print_comparison_table(experiments):
    """Print formatted comparison table"""

    print("\n" + "="*80)
    print("KLS EXPERIMENTS COMPARISON - Step-Count Effect on Korean Data")
    print("="*80)

    # Training configuration
    print("\n### Training Configuration")
    print(f"{'Experiment':<20} {'Epochs':<10} {'Steps':<10} {'Time (hours)':<15}")
    print("-"*80)
    print(f"{'KLS 11K @ 10ep':<20} {'10':<10} {'860':<10} {'~0.9':<15}")
    print(f"{'KLS 11K @ 50ep':<20} {'50':<10} {'4,300':<10} {'~4.8':<15}")
    print(f"{'KLS 11K @ 100ep':<20} {'100':<10} {'8,600':<10} {'~9.3':<15}")

    # Retrieval results
    print("\n### Retrieval Performance")
    print(f"{'Experiment':<20} {'Recall@1':<12} {'Recall@5':<12} {'Recall@10':<12} {'MRR':<12}")
    print("-"*80)

    for exp_name, exp_data in experiments.items():
        if exp_data is None:
            print(f"{exp_name:<20} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12}")
            continue

        retrieval = exp_data.get('retrieval', {})
        r1 = retrieval.get('recall@1', 0)
        r5 = retrieval.get('recall@5', 0)
        r10 = retrieval.get('recall@10', 0)
        mrr = retrieval.get('mrr', 0)

        print(f"{exp_name:<20} {r1:<12.3f} {r5:<12.3f} {r10:<12.3f} {mrr:<12.3f}")

    # NLI results
    print("\n### NLI Performance")
    print(f"{'Experiment':<20} {'Accuracy':<12} {'F1-macro':<12}")
    print("-"*80)

    for exp_name, exp_data in experiments.items():
        if exp_data is None:
            print(f"{exp_name:<20} {'N/A':<12} {'N/A':<12}")
            continue

        nli = exp_data.get('nli', {})
        acc = nli.get('accuracy', 0)
        f1 = nli.get('f1_macro', 0)

        print(f"{exp_name:<20} {acc:<12.3f} {f1:<12.3f}")

    # Classification results
    print("\n### Classification Performance")
    print(f"{'Experiment':<20} {'Accuracy':<12} {'F1-macro':<12}")
    print("-"*80)

    for exp_name, exp_data in experiments.items():
        if exp_data is None:
            print(f"{exp_name:<20} {'N/A':<12} {'N/A':<12}")
            continue

        classification = exp_data.get('classification', {})
        acc = classification.get('accuracy', 0)
        f1 = classification.get('f1_macro', 0)

        print(f"{exp_name:<20} {acc:<12.3f} {f1:<12.3f}")

def analyze_step_effect(experiments):
    """Analyze the effect of step count on performance"""

    print("\n" + "="*80)
    print("ANALYSIS: Step-Count Effect")
    print("="*80)

    baseline = experiments.get('KLS 11K @ 10ep')
    extended = experiments.get('KLS 11K @ 50ep')
    matched = experiments.get('KLS 11K @ 100ep')

    if baseline and extended:
        print("\n### Baseline → Extended (10ep → 50ep, 5× steps)")

        base_r1 = baseline.get('retrieval', {}).get('recall@1', 0)
        ext_r1 = extended.get('retrieval', {}).get('recall@1', 0)
        improvement = (ext_r1 - base_r1) / base_r1 * 100 if base_r1 > 0 else 0

        print(f"  Recall@1: {base_r1:.3f} → {ext_r1:.3f} ({improvement:+.1f}%)")

        base_mrr = baseline.get('retrieval', {}).get('mrr', 0)
        ext_mrr = extended.get('retrieval', {}).get('mrr', 0)
        improvement = (ext_mrr - base_mrr) / base_mrr * 100 if base_mrr > 0 else 0

        print(f"  MRR: {base_mrr:.3f} → {ext_mrr:.3f} ({improvement:+.1f}%)")

    if extended and matched:
        print("\n### Extended → Matched (50ep → 100ep, 2× steps)")

        ext_r1 = extended.get('retrieval', {}).get('recall@1', 0)
        mat_r1 = matched.get('retrieval', {}).get('recall@1', 0)
        improvement = (mat_r1 - ext_r1) / ext_r1 * 100 if ext_r1 > 0 else 0

        print(f"  Recall@1: {ext_r1:.3f} → {mat_r1:.3f} ({improvement:+.1f}%)")

        ext_mrr = extended.get('retrieval', {}).get('mrr', 0)
        mat_mrr = matched.get('retrieval', {}).get('mrr', 0)
        improvement = (mat_mrr - ext_mrr) / ext_mrr * 100 if ext_mrr > 0 else 0

        print(f"  MRR: {ext_mrr:.3f} → {mat_mrr:.3f} ({improvement:+.1f}%)")

    print("\n### Key Findings")
    print("  - Step count effect on KLS Korean data")
    print("  - Comparison with ACCN Chinese data results")
    print("  - Overfitting analysis (if 100ep shows degradation)")

def main():
    """Main comparison script"""

    # Define experiments
    experiments = {
        'KLS 11K @ 10ep': load_results('results/kls_coverage/11k_10ep'),
        'KLS 11K @ 50ep': load_results('results/kls_coverage/11k_50ep'),
        'KLS 11K @ 100ep': load_results('results/kls_coverage/11k_100ep'),
    }

    # Print comparison table
    print_comparison_table(experiments)

    # Analyze step effect
    analyze_step_effect(experiments)

    # Save report
    output_dir = Path('results/kls_coverage')
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / f'comparison_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'

    print(f"\n\nReport will be saved to: {report_path}")
    print("\nTo compare with ACCN experiments, run:")
    print("  python scripts/compare_kls_vs_accn.py")

if __name__ == '__main__':
    main()
