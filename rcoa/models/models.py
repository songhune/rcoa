#!/usr/bin/env python3
"""
Model Architectures for R-CoA Baseline Comparison
Includes:
1. Vanilla XLM-RoBERTa (no projection, CLS pooling)
2. Standard Bi-Encoder (CLS + linear projection)
3. R-CoA with Anchor Head (full model)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from typing import Optional, Literal

class VanillaEncoder(nn.Module):
    """
    Baseline 1: Vanilla XLM-RoBERTa
    - Optional projection head (for fair comparison)
    - Simple CLS/Mean token pooling
    - Direct embedding comparison when projection_dim=None
    """

    def __init__(self, base_model, pooling: Literal["cls", "mean"] = "cls", projection_dim: Optional[int] = None):
        super().__init__()
        self.encoder = base_model
        self.pooling = pooling
        self.projection_dim = projection_dim

        # Handle both hidden_size (text models) and hidden_sizes (vision models like VAN)
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'hidden_sizes'):
            self.hidden_size = self.encoder.config.hidden_sizes[-1]  # Use last layer size
        else:
            raise AttributeError("Model config has neither 'hidden_size' nor 'hidden_sizes'")

        # Optional projection for fair comparison
        if projection_dim is not None:
            self.projector = nn.Linear(self.hidden_size, projection_dim)
        else:
            self.projector = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the encoder"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask):
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Pooling
        if self.pooling == "cls":
            # CLS token pooling
            embedding = outputs.last_hidden_state[:, 0, :]
        elif self.pooling == "mean":
            # Mean pooling with attention mask
            token_embeddings = outputs.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embedding = sum_embeddings / sum_mask
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # Optional projection
        if self.projector is not None:
            embedding = self.projector(embedding)

        # L2 normalize
        embedding = F.normalize(embedding, p=2, dim=1)

        return embedding


class StandardBiEncoder(nn.Module):
    """
    Baseline 2: Standard Bi-Encoder
    - CLS token pooling
    - Single linear projection
    - Simpler than R-CoA anchor head
    """

    def __init__(self, base_model, projection_dim: int = 256):
        super().__init__()
        self.encoder = base_model
        self.projection_dim = projection_dim
        # Handle both hidden_size (text models) and hidden_sizes (vision models like VAN)
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'hidden_sizes'):
            self.hidden_size = self.encoder.config.hidden_sizes[-1]  # Use last layer size
        else:
            raise AttributeError("Model config has neither 'hidden_size' nor 'hidden_sizes'")

        # Simple linear projection
        self.projector = nn.Linear(self.hidden_size, projection_dim)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the encoder"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask):
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # CLS token
        cls_embedding = outputs.last_hidden_state[:, 0, :]

        # Project
        projected = self.projector(cls_embedding)

        # L2 normalize
        projected = F.normalize(projected, p=2, dim=1)

        return projected


class RCoAModel(nn.Module):
    """
    Full R-CoA Model with Anchor Head
    - CLS token pooling
    - Multi-layer projection with non-linearity
    - Layer normalization
    - Dropout for regularization
    """

    def __init__(
        self,
        base_model,
        projection_dim: int = 256,
        dropout: float = 0.1,
        use_layer_norm: bool = True
    ):
        super().__init__()
        self.encoder = base_model
        self.projection_dim = projection_dim
        # Handle both hidden_size (text models) and hidden_sizes (vision models like VAN)
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'hidden_sizes'):
            self.hidden_size = self.encoder.config.hidden_sizes[-1]  # Use last layer size
        else:
            raise AttributeError("Model config has neither 'hidden_size' nor 'hidden_sizes'")

        # Anchor projection head (multi-layer with non-linearity)
        layers = [
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, projection_dim)
        ]

        if use_layer_norm:
            layers.append(nn.LayerNorm(projection_dim))

        self.anchor_head = nn.Sequential(*layers)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the encoder"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask):
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # CLS token pooling
        cls_embedding = outputs.last_hidden_state[:, 0, :]

        # Project through anchor head
        anchor_embedding = self.anchor_head(cls_embedding)

        # L2 normalize
        anchor_embedding = F.normalize(anchor_embedding, p=2, dim=1)

        return anchor_embedding


class RCoAModelSimple(nn.Module):
    """
    Simplified R-CoA (Ablation)
    - Removes dropout
    - Single projection layer
    - For ablation studies
    """

    def __init__(self, base_model, projection_dim: int = 256):
        super().__init__()
        self.encoder = base_model
        self.projection_dim = projection_dim
        # Handle both hidden_size (text models) and hidden_sizes (vision models like VAN)
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'hidden_sizes'):
            self.hidden_size = self.encoder.config.hidden_sizes[-1]  # Use last layer size
        else:
            raise AttributeError("Model config has neither 'hidden_size' nor 'hidden_sizes'")

        # Simplified anchor head
        self.anchor_head = nn.Sequential(
            nn.Linear(self.hidden_size, projection_dim),
            nn.LayerNorm(projection_dim)
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the encoder"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        anchor_embedding = self.anchor_head(cls_embedding)
        anchor_embedding = F.normalize(anchor_embedding, p=2, dim=1)
        return anchor_embedding


def create_model(
    model_type: Literal["vanilla", "biencoder", "rcoa", "rcoa_simple", "rcoa_v2"],
    base_model_name: str = "FacebookAI/xlm-roberta-large",
    projection_dim: Optional[int] = 256,
    pooling: str = "cls",
    dropout: float = 0.1,
    use_layer_norm: bool = True,
    apply_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lambda_infonce: float = 1.0,
    lambda_transe: float = 1.0,
    use_infonce: bool = True,
    use_transe: bool = True,
    kg_regularization_weight: float = 0.05
):
    """
    Factory function to create models

    Args:
        model_type: Type of model architecture
        base_model_name: Hugging Face model name
        projection_dim: Projection dimension
        pooling: Pooling method for vanilla encoder
        dropout: Dropout rate for R-CoA
        use_layer_norm: Use layer normalization
        apply_lora: Apply LoRA to base model
        lora_r: LoRA rank
        lora_alpha: LoRA alpha

    Returns:
        model: The created model
    """
    from transformers import AutoModel

    # Load base model
    print(f"[MODEL] Loading base model: {base_model_name}")
    base_model = AutoModel.from_pretrained(base_model_name)

    # Apply LoRA if requested
    if apply_lora:
        from peft import LoraConfig, get_peft_model, TaskType

        print(f"[MODEL] Applying LoRA (r={lora_r}, alpha={lora_alpha})")
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["query", "key", "value"],
            lora_dropout=0.1,
            bias="none"
        )
        base_model = get_peft_model(base_model, lora_config)
        base_model.print_trainable_parameters()

    # Create model based on type
    if model_type == "vanilla":
        print(f"[MODEL] Creating Vanilla Encoder (pooling={pooling}, projection_dim={projection_dim if projection_dim else 'None'})")
        model = VanillaEncoder(base_model, pooling=pooling, projection_dim=projection_dim)

    elif model_type == "biencoder":
        print(f"[MODEL] Creating Standard Bi-Encoder (projection_dim={projection_dim})")
        model = StandardBiEncoder(base_model, projection_dim=projection_dim)

    elif model_type == "rcoa":
        print(f"[MODEL] Creating R-CoA Model (projection_dim={projection_dim}, dropout={dropout})")
        model = RCoAModel(
            base_model,
            projection_dim=projection_dim,
            dropout=dropout,
            use_layer_norm=use_layer_norm
        )

    elif model_type == "rcoa_simple":
        print(f"[MODEL] Creating Simplified R-CoA (projection_dim={projection_dim})")
        model = RCoAModelSimple(base_model, projection_dim=projection_dim)

    elif model_type == "rcoa_v2":
        print(f"[MODEL] Creating R-CoA v2 with KG-based Collapse Prevention")
        print(f"  - projection_dim={projection_dim}, InfoNCE={use_infonce}, KG_Regularization={use_transe}")
        model = RCoAv2Model(
            base_model,
            projection_dim=projection_dim,
            dropout=dropout,
            use_layer_norm=use_layer_norm,
            lambda_infonce=lambda_infonce,
            lambda_transe=lambda_transe,
            use_infonce=use_infonce,
            use_transe=use_transe,
            num_categories=0,  # Will be set by trainer
            num_exam_types=0,  # Will be set by trainer
            num_sources=0,     # Will be set by trainer
            kg_regularization_weight=kg_regularization_weight
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[MODEL] Total parameters: {total_params:,}")
    print(f"[MODEL] Trainable parameters: {trainable_params:,}")
    print(f"[MODEL] Trainable %: {100 * trainable_params / total_params:.2f}%")

    return model


def get_embedding_dim(model):
    """Get the output embedding dimension of a model"""
    if isinstance(model, VanillaEncoder):
        # Return projection_dim if projection is used, otherwise hidden_size
        return model.projection_dim if model.projection_dim is not None else model.hidden_size
    elif isinstance(model, (StandardBiEncoder, RCoAModel, RCoAModelSimple)):
        return model.projection_dim
    else:
        raise ValueError(f"Unknown model type: {type(model)}")


class RCoAv2Model(nn.Module):
    """
    R-CoA v2: KG-Regularized Cross-lingual Alignment (Collapse Prevention)

    Key Innovation:
    - Shared embedding space for Chinese (high-resource) and Korean (low-resource)
    - KG-based structural regularization prevents Korean embedding collapse
    - Metadata prototypes act as "anchors" to maintain Korean space structure

    Architecture:
    - Base Encoder (XLM-R): Shared multilingual encoder
    - Projection Head: Maps to shared cross-lingual space
    - KG Regularizer: Prevents collapse via metadata-based prototypes
    - Combined loss: λ₁·L_CrossLingual + λ₂·L_CollapsePrevent
    """

    def __init__(
        self,
        base_model,
        projection_dim: int = 256,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
        lambda_infonce: float = 1.0,
        lambda_transe: float = 1.0,
        use_infonce: bool = True,
        use_transe: bool = True,
        num_categories: int = 0,
        num_exam_types: int = 0,
        num_sources: int = 0,
        kg_regularization_weight: float = 0.2
    ):
        super().__init__()
        self.encoder = base_model
        self.projection_dim = projection_dim
        self.kg_regularization_weight = kg_regularization_weight

        # Get hidden size
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'hidden_sizes'):
            self.hidden_size = self.encoder.config.hidden_sizes[-1]
        else:
            raise AttributeError("Model config has neither 'hidden_size' nor 'hidden_sizes'")

        # Loss weights
        self.lambda_infonce = lambda_infonce
        self.lambda_transe = lambda_transe
        self.use_infonce = use_infonce
        self.use_transe = use_transe

        # Shared Projection Head (for both Chinese and Korean)
        # This is the main cross-lingual alignment space
        projection_layers = [
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, projection_dim)
        ]
        if use_layer_norm:
            projection_layers.append(nn.LayerNorm(projection_dim))
        self.projection_head = nn.Sequential(*projection_layers)

        # KG-based Collapse Prevention (for Korean only)
        # These prototypes act as "anchors" to prevent embedding collapse
        if use_transe and num_categories > 0:
            # Category prototypes (most important for structure)
            self.category_prototypes = nn.Embedding(num_categories, projection_dim)
            nn.init.xavier_uniform_(self.category_prototypes.weight)

            # Optional: exam type and source prototypes
            if num_exam_types > 0:
                self.exam_prototypes = nn.Embedding(num_exam_types, projection_dim)
                nn.init.xavier_uniform_(self.exam_prototypes.weight)
            else:
                self.exam_prototypes = None

            if num_sources > 0:
                self.source_prototypes = nn.Embedding(num_sources, projection_dim)
                nn.init.xavier_uniform_(self.source_prototypes.weight)
            else:
                self.source_prototypes = None
        else:
            self.category_prototypes = None
            self.exam_prototypes = None
            self.source_prototypes = None

        # Note: We don't create separate anchor_head/kg_head aliases
        # because shared tensors cause safetensors save errors
        # Instead, we use projection_head directly in forward()
        self.relation_embeddings = None

    def init_relation_embeddings(self, num_relations: int):
        """Initialize relation embeddings for TransE"""
        self.relation_embeddings = nn.Embedding(num_relations, self.projection_dim)
        nn.init.xavier_uniform_(self.relation_embeddings.weight)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the encoder"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask, mode='anchor',
                language='ko', metadata=None):
        """
        Forward pass with KG-based collapse prevention

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            mode: 'anchor' for shared space, 'kg' for metadata mode
            language: 'zh' (Chinese) or 'ko' (Korean) - determines regularization
            metadata: Dict with 'category_ids', 'exam_type_ids', 'source_ids' (optional)

        Returns:
            embedding: Normalized embeddings with optional KG regularization
        """
        # Encode
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]

        # Project to shared cross-lingual space
        embedding = self.projection_head(cls_embedding)

        # Apply KG regularization ONLY to Korean (low-resource language)
        # Chinese doesn't need regularization (high-resource)
        if (mode == 'anchor' and language == 'ko' and
            self.category_prototypes is not None and metadata is not None):

            # Get KG prototypes for this batch
            kg_anchor = torch.zeros_like(embedding)
            num_prototypes = 0

            if 'category_ids' in metadata and metadata['category_ids'] is not None:
                category_proto = self.category_prototypes(metadata['category_ids'])
                kg_anchor += category_proto
                num_prototypes += 1

            if self.exam_prototypes is not None and 'exam_type_ids' in metadata:
                if metadata['exam_type_ids'] is not None:
                    exam_proto = self.exam_prototypes(metadata['exam_type_ids'])
                    kg_anchor += exam_proto
                    num_prototypes += 1

            if self.source_prototypes is not None and 'source_ids' in metadata:
                if metadata['source_ids'] is not None:
                    source_proto = self.source_prototypes(metadata['source_ids'])
                    kg_anchor += source_proto
                    num_prototypes += 1

            # Average the prototypes
            if num_prototypes > 0:
                kg_anchor = kg_anchor / num_prototypes

                # Soft pull towards KG anchor (prevents collapse)
                # embedding = embedding + α * (anchor - embedding)
                # This maintains structure while allowing flexibility
                embedding = embedding + self.kg_regularization_weight * (kg_anchor - embedding)

        # Normalize
        embedding = F.normalize(embedding, p=2, dim=1)

        # Legacy compatibility: return in different modes
        if mode == 'both':
            results = {
                'anchor': embedding,
                'kg': embedding  # Same embedding in new design
            }
            return results
        else:
            return embedding


# Contrastive Loss Functions
def contrastive_loss(anchor, positive, negative, temperature=0.07):
    """
    Standard contrastive loss for triplet training

    Args:
        anchor: [batch_size, dim]
        positive: [batch_size, dim]
        negative: [batch_size, dim]
        temperature: Temperature scaling

    Returns:
        loss: Scalar loss
    """
    # Compute similarities
    pos_sim = F.cosine_similarity(anchor, positive, dim=1) / temperature
    neg_sim = F.cosine_similarity(anchor, negative, dim=1) / temperature

    # Contrastive loss
    logits = torch.stack([pos_sim, neg_sim], dim=1)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)

    loss = F.cross_entropy(logits, labels)

    return loss


def triplet_loss(anchor, positive, negative, margin=0.5):
    """
    Triplet loss with margin

    Args:
        anchor: [batch_size, dim]
        positive: [batch_size, dim]
        negative: [batch_size, dim]
        margin: Margin for triplet loss

    Returns:
        loss: Scalar loss
    """
    pos_dist = 1 - F.cosine_similarity(anchor, positive, dim=1)
    neg_dist = 1 - F.cosine_similarity(anchor, negative, dim=1)

    loss = F.relu(pos_dist - neg_dist + margin).mean()

    return loss


def infonce_loss(anchor, positive, negatives=None, temperature=0.07, use_in_batch_negatives=True):
    """
    InfoNCE (Information Noise Contrastive Estimation) Loss

    InfoNCE uses many negatives (in-batch negatives) for better contrastive learning.
    This is the key difference from simple 1-vs-1 contrastive loss.

    Args:
        anchor: [batch_size, dim] - query embeddings
        positive: [batch_size, dim] - positive embeddings
        negatives: [batch_size, K, dim] - explicit negative embeddings (optional)
        temperature: Temperature for scaling
        use_in_batch_negatives: Use all other samples in batch as negatives

    Returns:
        loss: Scalar loss
    """
    batch_size = anchor.size(0)

    # Compute positive similarities
    pos_sim = F.cosine_similarity(anchor, positive, dim=1) / temperature  # [batch_size]

    if use_in_batch_negatives:
        # Use all other samples in the batch as negatives (SimCLR style)
        # Compute similarity matrix: anchor vs all positives
        sim_matrix = torch.matmul(anchor, positive.t()) / temperature  # [batch_size, batch_size]

        # Mask out self-similarities (diagonal)
        mask = torch.eye(batch_size, device=anchor.device).bool()
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))

        # InfoNCE loss: -log(exp(pos) / (exp(pos) + sum(exp(neg))))
        # Equivalent to: softmax cross-entropy where positive is the correct class
        labels = torch.arange(batch_size, device=anchor.device)
        logits = torch.cat([pos_sim.unsqueeze(1), sim_matrix], dim=1)  # [batch_size, batch_size+1]

        # Remove the diagonal from logits for proper negative sampling
        # We want: [batch_size, batch_size] where position i has pos_sim at column i
        # and neg_sims at all other columns
        logits_for_loss = sim_matrix.clone()
        logits_for_loss[labels, labels] = pos_sim

        # Cross-entropy with in-batch negatives
        loss = F.cross_entropy(logits_for_loss, labels)

    elif negatives is not None:
        # Use explicit negatives
        # negatives: [batch_size, K, dim]
        K = negatives.size(1)
        neg_sims = []
        for k in range(K):
            neg_sim = F.cosine_similarity(anchor, negatives[:, k, :], dim=1) / temperature
            neg_sims.append(neg_sim)

        neg_sims = torch.stack(neg_sims, dim=1)  # [batch_size, K]

        # InfoNCE: -log(exp(pos) / (exp(pos) + sum(exp(neg))))
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sims], dim=1)  # [batch_size, K+1]
        labels = torch.zeros(batch_size, dtype=torch.long, device=anchor.device)

        loss = F.cross_entropy(logits, labels)

    else:
        raise ValueError("Either use_in_batch_negatives=True or negatives must be provided")

    return loss


def transe_loss(head_emb, relation_emb, tail_emb, margin=1.0, negative_tail_emb=None):
    """
    TransE Loss for Knowledge Graph Embeddings

    TransE models relationships as translations: h + r ≈ t

    Args:
        head_emb: [batch_size, dim] - head entity embeddings
        relation_emb: [batch_size, dim] - relation embeddings
        tail_emb: [batch_size, dim] - tail entity embeddings (positive)
        margin: Margin for ranking loss
        negative_tail_emb: [batch_size, dim] - negative tail embeddings

    Returns:
        loss: Scalar loss
    """
    # Positive score: ||h + r - t||
    pos_score = torch.norm(head_emb + relation_emb - tail_emb, p=2, dim=1)

    if negative_tail_emb is not None:
        # Negative score: ||h + r - t'||
        neg_score = torch.norm(head_emb + relation_emb - negative_tail_emb, p=2, dim=1)

        # Margin ranking loss: max(0, margin + pos_score - neg_score)
        loss = F.relu(margin + pos_score - neg_score).mean()
    else:
        # Without explicit negatives, just minimize positive distance
        loss = pos_score.mean()

    return loss


if __name__ == "__main__":
    # Test model creation
    print("="*70)
    print("Testing Model Creation")
    print("="*70)

    for model_type in ["vanilla", "biencoder", "rcoa", "rcoa_simple"]:
        print(f"\n{'='*70}")
        print(f"Model Type: {model_type}")
        print(f"{'='*70}")

        try:
            # Create model (without LoRA for quick testing)
            model = create_model(
                model_type=model_type,
                base_model_name="FacebookAI/xlm-roberta-base",  # Use base for testing
                apply_lora=False
            )

            # Test forward pass
            dummy_input_ids = torch.randint(0, 1000, (2, 128))
            dummy_attention_mask = torch.ones(2, 128)

            output = model(dummy_input_ids, dummy_attention_mask)
            print(f"Output shape: {output.shape}")
            print(f"Embedding dim: {get_embedding_dim(model)}")

        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "="*70)
    print("Model Testing Complete")
    print("="*70)
