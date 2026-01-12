#!/usr/bin/env python3
"""
Quick evaluation script for KLS checkpoints on cross-lingual retrieval
"""

import os
import sys
import json
import torch
import argparse
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from rcoa.models.rcoa_v3 import create_rcoa_v3_model
from transformers import AutoTokenizer

def load_test_data(data_path, limit=500):
    """Load test data"""
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            data.append(item)
            if len(data) >= limit:
                break
    return data

def evaluate_retrieval(model, tokenizer, test_data, device='cuda', mode='anchor'):
    """Evaluate cross-lingual retrieval"""
    model.eval()

    chinese_texts = [item['text'] for item in test_data]
    korean_texts = [item['positive'] for item in test_data]

    # Encode Chinese
    print("Encoding Chinese texts...")
    chinese_embeds = []
    with torch.no_grad():
        for i in tqdm(range(0, len(chinese_texts), 32)):
            batch = chinese_texts[i:i+32]
            inputs = tokenizer(batch, padding=True, truncation=True,
                             max_length=512, return_tensors='pt').to(device)

            if mode == 'anchor':
                embeds = model.get_anchor_embedding(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )
            elif mode == 'kg':
                embeds = model.get_kg_embedding(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )
            else:  # both
                embeds = model(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )

            chinese_embeds.append(embeds.cpu())

    chinese_embeds = torch.cat(chinese_embeds, dim=0)

    # Encode Korean
    print("Encoding Korean texts...")
    korean_embeds = []
    with torch.no_grad():
        for i in tqdm(range(0, len(korean_texts), 32)):
            batch = korean_texts[i:i+32]
            inputs = tokenizer(batch, padding=True, truncation=True,
                             max_length=512, return_tensors='pt').to(device)

            if mode == 'anchor':
                embeds = model.get_anchor_embedding(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )
            elif mode == 'kg':
                embeds = model.get_kg_embedding(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )
            else:  # both
                embeds = model(
                    inputs['input_ids'],
                    inputs['attention_mask']
                )

            korean_embeds.append(embeds.cpu())

    korean_embeds = torch.cat(korean_embeds, dim=0)

    # Compute similarity
    print("Computing similarities...")
    similarity = torch.matmul(chinese_embeds, korean_embeds.t())

    # Compute metrics
    predictions = similarity.argmax(dim=1)
    correct = (predictions == torch.arange(len(test_data))).sum().item()

    recall_at_1 = correct / len(test_data)

    # Recall@5
    _, top5 = similarity.topk(5, dim=1)
    correct_at_5 = (top5 == torch.arange(len(test_data)).unsqueeze(1)).any(dim=1).sum().item()
    recall_at_5 = correct_at_5 / len(test_data)

    # Recall@10
    _, top10 = similarity.topk(10, dim=1)
    correct_at_10 = (top10 == torch.arange(len(test_data)).unsqueeze(1)).any(dim=1).sum().item()
    recall_at_10 = correct_at_10 / len(test_data)

    # MRR
    ranks = (similarity.argsort(dim=1, descending=True) == torch.arange(len(test_data)).unsqueeze(1)).nonzero()[:, 1] + 1
    mrr = (1.0 / ranks.float()).mean().item()

    return {
        'recall@1': recall_at_1,
        'recall@5': recall_at_5,
        'recall@10': recall_at_10,
        'mrr': mrr,
        'num_samples': len(test_data)
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint directory')
    parser.add_argument('--test_data', type=str,
                       default='data/splits/test_fast.jsonl',
                       help='Path to test data')
    parser.add_argument('--mode', type=str, default='anchor',
                       choices=['anchor', 'kg', 'both'],
                       help='Embedding mode to evaluate')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--limit', type=int, default=500,
                       help='Number of test samples')
    parser.add_argument('--experiment', type=str, default=None,
                       help='Experiment name for CSV tracking')
    parser.add_argument('--steps', type=int, default=None,
                       help='Training steps for CSV tracking')
    parser.add_argument('--csv_output', type=str,
                       default='results/retrieval_results.csv',
                       help='CSV file for tracking results')

    args = parser.parse_args()

    print("="*70)
    print("KLS Checkpoint Evaluation")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Test data: {args.test_data}")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print("="*70)

    # Load model
    print("\nLoading model...")
    model = create_rcoa_v3_model(
        base_model_name='FacebookAI/xlm-roberta-large',
        projection_dim=256,
        dropout=0.1,
        freeze_encoder=True,
        use_lora=True
    )

    checkpoint = torch.load(
        Path(args.checkpoint) / 'pytorch_model.bin',
        map_location='cpu'
    )
    model.load_state_dict(checkpoint, strict=False)
    model = model.to(args.device)
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    # Load test data
    print(f"\nLoading test data (limit={args.limit})...")
    test_data = load_test_data(args.test_data, limit=args.limit)
    print(f"Loaded {len(test_data)} samples")

    # Evaluate
    print(f"\nEvaluating with mode={args.mode}...")
    results = evaluate_retrieval(model, tokenizer, test_data,
                                 device=args.device, mode=args.mode)

    # Print results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"Mode: {args.mode}")
    print(f"Samples: {results['num_samples']}")
    print(f"Recall@1:  {results['recall@1']:.4f} ({results['recall@1']*100:.2f}%)")
    print(f"Recall@5:  {results['recall@5']:.4f} ({results['recall@5']*100:.2f}%)")
    print(f"Recall@10: {results['recall@10']:.4f} ({results['recall@10']*100:.2f}%)")
    print(f"MRR:       {results['mrr']:.4f}")
    print("="*70)

    # Save results to JSON
    output_dir = Path(args.checkpoint).parent.parent / 'results' / Path(args.checkpoint).name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f'evaluation_{args.mode}.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")

    # Append to CSV if requested
    if args.experiment and args.steps is not None:
        import csv
        csv_path = Path(args.csv_output)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        file_exists = csv_path.exists()

        # Add metadata
        row = {
            'experiment': args.experiment,
            'steps': args.steps,
            'checkpoint': args.checkpoint,
            'mode': args.mode,
            'num_samples': results['num_samples'],
            'recall@1': results['recall@1'],
            'recall@5': results['recall@5'],
            'recall@10': results['recall@10'],
            'mrr': results['mrr']
        }

        fieldnames = ['experiment', 'steps', 'checkpoint', 'mode', 'num_samples',
                     'recall@1', 'recall@5', 'recall@10', 'mrr']

        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"✓ Results appended to CSV: {csv_path}")

if __name__ == '__main__':
    main()
