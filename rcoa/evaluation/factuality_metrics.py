#!/usr/bin/env python3
"""
Factuality & Provenance Evaluator for R-CoA v3

Evaluates 4 aspects of knowledge preservation:
1. TransE Consistency: Verify h+r≈t relations
2. Source Clustering: Same-source texts cluster together
3. Cross-lingual Alignment: Chinese↔Korean semantic preservation
4. Metadata Preservation: Exam type, year, category in embeddings
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from lib.utils.metrics import (
    triplet_distance,
    silhouette_score_from_embeddings,
    alignment_gap
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


class FactualityEvaluator:
    """
    Evaluate factuality and provenance in R-CoA v3

    Four evaluation aspects:
    1. KG triplet consistency (TransE: h+r≈t)
    2. Source information preservation (clustering)
    3. Cross-lingual semantic preservation (alignment)
    4. Metadata consistency (linear probes)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        kg_triplets: List[Dict],
        metadata: Dict,
        config: Dict,
        device: str = 'cuda'
    ):
        """
        Initialize factuality evaluator

        Args:
            model: R-CoA v3 model
            tokenizer: Tokenizer
            kg_triplets: List of KG triplets
            metadata: Metadata vocabulary
            config: Configuration dict
            device: Device
        """
        self.model = model
        self.tokenizer = tokenizer
        self.kg_triplets = kg_triplets
        self.metadata = metadata
        self.config = config
        self.device = device

        # Load relation vocabulary
        relation_vocab_path = Path(config['data']['relation_vocab'])
        with open(relation_vocab_path) as f:
            self.relation_vocab = json.load(f)

        # Create reverse mapping (id -> name)
        self.id_to_relation = {v: k for k, v in self.relation_vocab.items()}

        self.model.eval()

        print(f"[FactualityEvaluator] Initialized with {len(kg_triplets)} KG triplets")

    @torch.no_grad()
    def encode_texts(
        self,
        texts: List[str],
        mode: str = 'kg',
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Encode texts using R-CoA v3

        Args:
            texts: List of texts
            mode: 'anchor' or 'kg'
            batch_size: Batch size

        Returns:
            embeddings: [N, dim] numpy array
        """
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)

            batch_embeddings = self.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                mode=mode,
                enable_reasoning=False
            )

            embeddings.append(batch_embeddings.cpu().numpy())

        return np.vstack(embeddings)

    def evaluate_transe_consistency(self, sample_size: int = 1000) -> Dict[str, Any]:
        """
        Evaluate TransE consistency: h + r ≈ t

        Args:
            sample_size: Number of triplets to evaluate

        Returns:
            Dictionary with consistency metrics
        """
        print("\n[1/4] TransE Consistency Evaluation")
        print("="*70)

        # Sample triplets
        sampled_triplets = self.kg_triplets[:min(sample_size, len(self.kg_triplets))]

        print(f"  Evaluating {len(sampled_triplets)} triplets...")

        # Get relation embeddings from model
        relation_embeddings = self.model.relation_embeddings.weight.detach().cpu().numpy()

        threshold = self.config['evaluation']['factuality']['transe']['threshold']

        distances_per_relation = defaultdict(list)
        all_distances = []

        for triplet in tqdm(sampled_triplets, desc="  Computing TransE distances"):
            # Extract head, relation, tail texts
            head_text = triplet['head_text']
            tail_text = triplet['tail_text']
            relation_name = triplet['relation']

            # Map relation name to ID
            relation_id = self.relation_vocab[relation_name]

            # Encode head and tail using kg mode
            head_emb = self.encode_texts([head_text], mode='kg')[0]
            tail_emb = self.encode_texts([tail_text], mode='kg')[0]

            # Get relation embedding
            rel_emb = relation_embeddings[relation_id]

            # Compute distance: ||h + r - t||
            h_tensor = torch.from_numpy(head_emb).unsqueeze(0)
            r_tensor = torch.from_numpy(rel_emb).unsqueeze(0)
            t_tensor = torch.from_numpy(tail_emb).unsqueeze(0)

            distance = triplet_distance(h_tensor, r_tensor, t_tensor).item()

            all_distances.append(distance)
            distances_per_relation[relation_name].append(distance)

        # Compute overall accuracy (distance < threshold)
        consistent_triplets = sum(1 for d in all_distances if d < threshold)
        overall_accuracy = consistent_triplets / len(all_distances)

        # Per-relation accuracy
        per_relation_metrics = {}
        for relation_name, distances in distances_per_relation.items():
            consistent = sum(1 for d in distances if d < threshold)
            accuracy = consistent / len(distances)
            mean_dist = np.mean(distances)

            per_relation_metrics[relation_name] = {
                'accuracy': accuracy,
                'mean_distance': mean_dist,
                'num_triplets': len(distances)
            }

        results = {
            'overall_accuracy': overall_accuracy,
            'mean_distance': np.mean(all_distances),
            'std_distance': np.std(all_distances),
            'median_distance': np.median(all_distances),
            'threshold': threshold,
            'per_relation': per_relation_metrics,
            'num_triplets': len(all_distances)
        }

        print(f"\n  Overall Accuracy: {overall_accuracy:.4f}")
        print(f"  Mean Distance: {np.mean(all_distances):.4f}")
        print(f"  Threshold: {threshold}")

        return results

    def evaluate_source_clustering(self, test_samples: List[Dict]) -> Dict[str, Any]:
        """
        Evaluate source information preservation via clustering

        Args:
            test_samples: Test samples with 'source' field

        Returns:
            Dictionary with clustering metrics
        """
        print("\n[2/4] Source Clustering Evaluation")
        print("="*70)

        # Group samples by source
        samples_by_source = defaultdict(list)
        for sample in test_samples:
            source = sample.get('source', 'unknown')
            samples_by_source[source].append(sample)

        # Filter sources with minimum samples
        min_samples = self.config['evaluation']['factuality']['source_clustering']['min_cluster_samples']
        filtered_sources = {
            source: samples
            for source, samples in samples_by_source.items()
            if len(samples) >= min_samples
        }

        print(f"  Sources: {len(filtered_sources)} (min {min_samples} samples each)")

        # Collect texts and labels
        texts = []
        labels = []
        source_to_id = {source: idx for idx, source in enumerate(filtered_sources.keys())}

        for source, samples in filtered_sources.items():
            for sample in samples:
                texts.append(sample['text'])
                labels.append(source_to_id[source])

        print(f"  Encoding {len(texts)} texts (kg mode)...")

        # Encode texts
        embeddings = self.encode_texts(texts, mode='kg')

        # Compute silhouette score
        silhouette = silhouette_score_from_embeddings(embeddings, np.array(labels))

        # Compute intra-source vs inter-source similarity
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(embeddings)

        intra_similarities = []
        inter_similarities = []

        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if labels[i] == labels[j]:
                    intra_similarities.append(similarity_matrix[i, j])
                else:
                    inter_similarities.append(similarity_matrix[i, j])

        # Source purity: Train a classifier to predict source
        train_emb, test_emb, train_labels, test_labels = train_test_split(
            embeddings, labels, test_size=0.2, random_state=42, stratify=labels
        )

        classifier = LogisticRegression(max_iter=1000, random_state=42)
        classifier.fit(train_emb, train_labels)
        predictions = classifier.predict(test_emb)
        source_purity = accuracy_score(test_labels, predictions)

        results = {
            'silhouette_score': silhouette,
            'intra_source_similarity': np.mean(intra_similarities),
            'inter_source_similarity': np.mean(inter_similarities),
            'similarity_gap': np.mean(intra_similarities) - np.mean(inter_similarities),
            'source_purity': source_purity,
            'num_sources': len(filtered_sources),
            'num_samples': len(texts)
        }

        print(f"\n  Silhouette Score: {silhouette:.4f}")
        print(f"  Intra-source Similarity: {results['intra_source_similarity']:.4f}")
        print(f"  Inter-source Similarity: {results['inter_source_similarity']:.4f}")
        print(f"  Source Purity: {source_purity:.4f}")

        return results

    def evaluate_crosslingual_alignment(
        self,
        parallel_pairs: List[Tuple[str, str]]
    ) -> Dict[str, Any]:
        """
        Evaluate cross-lingual semantic preservation

        Args:
            parallel_pairs: List of (Chinese, Korean) parallel text pairs

        Returns:
            Dictionary with alignment metrics
        """
        print("\n[3/4] Cross-lingual Alignment Evaluation")
        print("="*70)

        num_pairs = len(parallel_pairs)
        print(f"  Evaluating {num_pairs} parallel pairs...")

        # Extract Chinese and Korean texts
        chinese_texts = [pair[0] for pair in parallel_pairs]
        korean_texts = [pair[1] for pair in parallel_pairs]

        # Encode using anchor mode (cross-lingual alignment)
        print("  Encoding Chinese texts (anchor mode)...")
        chinese_embeddings = self.encode_texts(chinese_texts, mode='anchor')

        print("  Encoding Korean texts (anchor mode)...")
        korean_embeddings = self.encode_texts(korean_texts, mode='anchor')

        # Compute parallel similarities
        from sklearn.metrics.pairwise import cosine_similarity
        parallel_sims = []
        for i in range(num_pairs):
            sim = cosine_similarity(
                chinese_embeddings[i:i+1],
                korean_embeddings[i:i+1]
            )[0, 0]
            parallel_sims.append(sim)

        # Compute random (non-parallel) similarities
        random_sims = []
        np.random.seed(42)
        for _ in range(num_pairs):
            i = np.random.randint(0, num_pairs)
            j = np.random.randint(0, num_pairs)
            if i != j:
                sim = cosine_similarity(
                    chinese_embeddings[i:i+1],
                    korean_embeddings[j:j+1]
                )[0, 0]
                random_sims.append(sim)

        # Compute alignment gap
        parallel_sim_t = torch.tensor(parallel_sims)
        random_sim_t = torch.tensor(random_sims)
        gap = alignment_gap(parallel_sim_t, random_sim_t)

        # Retrieval accuracy (find correct Korean for each Chinese)
        chinese_emb_t = torch.from_numpy(chinese_embeddings)
        korean_emb_t = torch.from_numpy(korean_embeddings)

        from lib.utils.metrics import compute_similarity_matrix
        similarity_matrix = compute_similarity_matrix(chinese_emb_t, korean_emb_t)
        _, top_indices = torch.max(similarity_matrix, dim=1)

        correct = sum(1 for i, pred_idx in enumerate(top_indices) if pred_idx == i)
        retrieval_accuracy = correct / num_pairs

        # MRR
        mrr = 0.0
        for i in range(num_pairs):
            ranked_indices = similarity_matrix[i].argsort(descending=True)
            rank = (ranked_indices == i).nonzero(as_tuple=True)[0].item() + 1
            mrr += 1.0 / rank
        mrr /= num_pairs

        results = {
            'parallel_similarity': np.mean(parallel_sims),
            'random_similarity': np.mean(random_sims),
            'alignment_gap': gap,
            'retrieval_accuracy': retrieval_accuracy,
            'mrr': mrr,
            'num_pairs': num_pairs
        }

        print(f"\n  Parallel Similarity: {results['parallel_similarity']:.4f}")
        print(f"  Random Similarity: {results['random_similarity']:.4f}")
        print(f"  Alignment Gap: {gap:.4f}")
        print(f"  Retrieval Accuracy: {retrieval_accuracy:.4f}")
        print(f"  MRR: {mrr:.4f}")

        return results

    def evaluate_metadata_preservation(self, test_samples: List[Dict]) -> Dict[str, Any]:
        """
        Evaluate metadata preservation via linear probes

        Args:
            test_samples: Test samples with metadata fields

        Returns:
            Dictionary with probe metrics
        """
        print("\n[4/4] Metadata Preservation Evaluation")
        print("="*70)

        # Extract texts and metadata
        texts = []
        categories = []
        exam_types = []
        years = []

        for sample in test_samples:
            metadata = sample.get('metadata', {})

            if 'category' in metadata:
                texts.append(sample['text'])
                categories.append(metadata.get('category', 'unknown'))
                exam_types.append(metadata.get('exam_type', 'unknown'))
                years.append(metadata.get('year', 0))

        if len(texts) == 0:
            print("  Warning: No metadata found in samples")
            return {}

        print(f"  Encoding {len(texts)} texts (kg mode)...")
        embeddings = self.encode_texts(texts, mode='kg')

        results = {}

        # 1. Category classification
        if len(set(categories)) > 1:
            print("\n  [Probe 1] Category Classification")
            category_to_id = {cat: idx for idx, cat in enumerate(set(categories))}
            category_labels = [category_to_id[cat] for cat in categories]

            X_train, X_test, y_train, y_test = train_test_split(
                embeddings, category_labels,
                test_size=0.2, random_state=42, stratify=category_labels
            )

            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_train, y_train)
            predictions = clf.predict(X_test)
            category_acc = accuracy_score(y_test, predictions)

            results['category_accuracy'] = category_acc
            print(f"    Category Accuracy: {category_acc:.4f}")

        # 2. Exam type classification
        if len(set(exam_types)) > 1:
            print("\n  [Probe 2] Exam Type Classification")
            exam_to_id = {exam: idx for idx, exam in enumerate(set(exam_types))}
            exam_labels = [exam_to_id[exam] for exam in exam_types]

            X_train, X_test, y_train, y_test = train_test_split(
                embeddings, exam_labels,
                test_size=0.2, random_state=42, stratify=exam_labels
            )

            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_train, y_train)
            predictions = clf.predict(X_test)
            exam_acc = accuracy_score(y_test, predictions)

            results['exam_type_accuracy'] = exam_acc
            print(f"    Exam Type Accuracy: {exam_acc:.4f}")

        # 3. Year prediction (regression)
        valid_years = [y for y in years if y > 1400 and y < 2000]
        if len(valid_years) > 10:
            print("\n  [Probe 3] Year Prediction (Regression)")
            year_embeddings = embeddings[:len(valid_years)]

            X_train, X_test, y_train, y_test = train_test_split(
                year_embeddings, valid_years,
                test_size=0.2, random_state=42
            )

            reg = LinearRegression()
            reg.fit(X_train, y_train)
            predictions = reg.predict(X_test)

            year_mae = mean_absolute_error(y_test, predictions)
            year_r2 = r2_score(y_test, predictions)

            results['year_mae'] = year_mae
            results['year_r2'] = year_r2
            print(f"    Year MAE: {year_mae:.2f} years")
            print(f"    Year R²: {year_r2:.4f}")

        # Overall metadata score
        scores = [v for k, v in results.items() if 'accuracy' in k]
        if scores:
            results['overall_metadata_score'] = np.mean(scores)

        return results

    def compute_all_factuality_metrics(
        self,
        test_samples: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        """
        Master function to compute all factuality metrics

        Args:
            test_samples: Optional test samples

        Returns:
            Complete factuality results
        """
        if test_samples is None:
            # Load from config
            test_path = Path(self.config['data']['test_set'])
            test_samples = []
            with open(test_path, 'r', encoding='utf-8') as f:
                for line in f:
                    test_samples.append(json.loads(line))

        # Prepare parallel pairs
        parallel_pairs = [
            (sample['text'], sample['positive'])
            for sample in test_samples[:500]
            if 'positive' in sample
        ]

        results = {
            'transe_consistency': self.evaluate_transe_consistency(),
            'source_clustering': self.evaluate_source_clustering(test_samples),
            'crosslingual_alignment': self.evaluate_crosslingual_alignment(parallel_pairs),
            'metadata_preservation': self.evaluate_metadata_preservation(test_samples)
        }

        print("\n" + "="*70)
        print("Factuality Evaluation Complete")
        print("="*70)

        return results


if __name__ == "__main__":
    print("\n✓ FactualityEvaluator module ready!")
