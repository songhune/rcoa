#!/usr/bin/env python3
"""
R-CoA v3: True Relation-aware Chain-of-Alignment

This is the REAL R-CoA architecture:
- Dual embedding spaces (anchor + kg)
- True TransE with h + r ≈ t
- Multi-hop reasoning capability
- Concatenated representation for downstream tasks
- Frozen encoder with LoRA for stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Literal
from transformers import AutoModel
from peft import get_peft_model, LoraConfig, TaskType


class RelationAttention(nn.Module):
    """
    Multi-hop reasoning via relation-aware attention

    Enables reasoning through chains: A → r1 → B → r2 → C
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, relation_context=None):
        """
        Args:
            x: [batch_size, dim]
            relation_context: Optional relation embeddings for attention
        """
        # Self-attention for reasoning
        x_unsqueeze = x.unsqueeze(1)  # [B, 1, dim]

        if relation_context is not None:
            # Use relation as key/value
            attn_out, _ = self.attention(x_unsqueeze, relation_context, relation_context)
        else:
            attn_out, _ = self.attention(x_unsqueeze, x_unsqueeze, x_unsqueeze)

        x = self.norm1(x + attn_out.squeeze(1))

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class RCoAv3Model(nn.Module):
    """
    R-CoA v3: Dual-Space Architecture

    Key Features:
    1. Frozen encoder (with optional LoRA)
    2. Separate anchor head (cross-lingual alignment)
    3. Separate KG head (relational reasoning)
    4. True TransE: h + r ≈ t
    5. Multi-hop reasoning module
    6. Concatenated representation (512-dim) for downstream tasks

    Architecture:
        XLM-R (frozen/LoRA)
            ↓
        ┌───────────┬────────────┐
        │           │            │
    Anchor Head  KG Head   (separate!)
      (256-dim)  (256-dim)
        │           │
    InfoNCE     TransE
        │           │
        └─────┬─────┘
              │
         Concat (512-dim)
              ↓
        Downstream tasks
    """

    def __init__(
        self,
        base_model_name: str = 'FacebookAI/xlm-roberta-large',
        projection_dim: int = 256,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
        freeze_encoder: bool = True,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        num_relations: int = 5,
        enable_multihop: bool = True,
        num_reasoning_layers: int = 2
    ):
        super().__init__()

        self.projection_dim = projection_dim
        self.freeze_encoder = freeze_encoder
        self.use_lora = use_lora
        self.enable_multihop = enable_multihop

        # Load base encoder
        print(f"[R-CoA v3] Loading base model: {base_model_name}")
        self.encoder = AutoModel.from_pretrained(base_model_name)

        # Get hidden size
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        else:
            raise AttributeError("Model config missing 'hidden_size'")

        # Freeze encoder and optionally add LoRA
        if freeze_encoder:
            print("[R-CoA v3] Freezing base encoder")
            for param in self.encoder.parameters():
                param.requires_grad = False

            if use_lora:
                print(f"[R-CoA v3] Applying LoRA (r={lora_r}, alpha={lora_alpha})")
                lora_config = LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=dropout,
                    target_modules=["query", "value"],
                    inference_mode=False
                )
                self.encoder = get_peft_model(self.encoder, lora_config)

        # Separate Anchor Head (Cross-lingual Alignment)
        print("[R-CoA v3] Creating anchor head (256-dim)")
        anchor_layers = [
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, projection_dim)
        ]
        if use_layer_norm:
            anchor_layers.append(nn.LayerNorm(projection_dim))
        self.anchor_head = nn.Sequential(*anchor_layers)

        # Separate KG Head (Relational Reasoning)
        print("[R-CoA v3] Creating KG head (256-dim)")
        kg_layers = [
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, projection_dim)
        ]
        if use_layer_norm:
            kg_layers.append(nn.LayerNorm(projection_dim))
        self.kg_head = nn.Sequential(*kg_layers)

        # TransE Relation Embeddings
        print(f"[R-CoA v3] Initializing {num_relations} relation embeddings")
        self.relation_embeddings = nn.Embedding(num_relations, projection_dim)
        nn.init.xavier_uniform_(self.relation_embeddings.weight)

        # Multi-hop Reasoning Module (optional)
        if enable_multihop:
            print(f"[R-CoA v3] Creating multi-hop reasoning ({num_reasoning_layers} layers)")
            self.reasoning_layers = nn.ModuleList([
                RelationAttention(projection_dim) for _ in range(num_reasoning_layers)
            ])
        else:
            self.reasoning_layers = None

        # Category prototypes (for backward compatibility with v2 data)
        self.category_prototypes = None

        print(f"[R-CoA v3] Total parameters: {sum(p.numel() for p in self.parameters()):,}")
        print(f"[R-CoA v3] Trainable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")

    def init_category_prototypes(self, num_categories: int):
        """Initialize category prototypes for KG space (optional)"""
        self.category_prototypes = nn.Embedding(num_categories, self.projection_dim)
        nn.init.xavier_uniform_(self.category_prototypes.weight)
        print(f"[R-CoA v3] Initialized {num_categories} category prototypes")

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for memory efficiency"""
        if hasattr(self.encoder, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs:
                self.encoder.gradient_checkpointing_enable(**gradient_checkpointing_kwargs)
            else:
                self.encoder.gradient_checkpointing_enable()

    def encode(self, input_ids, attention_mask):
        """
        Get base encoder representation

        Returns:
            hidden: [batch_size, hidden_size]
        """
        if self.freeze_encoder and not self.use_lora:
            with torch.no_grad():
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # CLS token
        hidden = outputs.last_hidden_state[:, 0, :]
        return hidden

    def forward(
        self,
        input_ids,
        attention_mask,
        mode: Literal['anchor', 'kg', 'both'] = 'both',
        kg_triplet: Optional[Dict] = None,
        enable_reasoning: bool = False
    ):
        """
        Forward pass through R-CoA v3

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            mode: Which embedding(s) to return
                - 'anchor': anchor head only (256-dim)
                - 'kg': KG head only (256-dim)
                - 'both': concatenated (512-dim)
            kg_triplet: Optional dict with 'head', 'relation', 'tail' for TransE
            enable_reasoning: Whether to apply multi-hop reasoning

        Returns:
            embeddings: Based on mode
                - anchor: [batch_size, 256]
                - kg: [batch_size, 256]
                - both: [batch_size, 512]
        """
        # Encode
        hidden = self.encode(input_ids, attention_mask)

        # Get embeddings from both heads
        anchor_emb = self.anchor_head(hidden)  # [B, 256]
        kg_emb = self.kg_head(hidden)  # [B, 256]

        # Optional: Apply multi-hop reasoning to KG embedding
        if enable_reasoning and self.reasoning_layers is not None:
            relation_context = None
            if kg_triplet is not None and 'relation' in kg_triplet:
                # Get relation embeddings for attention context
                relation_ids = kg_triplet['relation']
                relation_context = self.relation_embeddings(relation_ids).unsqueeze(1)

            for layer in self.reasoning_layers:
                kg_emb = layer(kg_emb, relation_context)

        # Normalize separately
        anchor_emb = F.normalize(anchor_emb, p=2, dim=1)
        kg_emb = F.normalize(kg_emb, p=2, dim=1)

        # Return based on mode
        if mode == 'anchor':
            return anchor_emb
        elif mode == 'kg':
            return kg_emb
        else:  # mode == 'both'
            # Concatenate for downstream tasks
            combined = torch.cat([anchor_emb, kg_emb], dim=1)  # [B, 512]
            return combined

    def get_anchor_embedding(self, input_ids, attention_mask):
        """Convenience method for anchor embedding only"""
        return self.forward(input_ids, attention_mask, mode='anchor')

    def get_kg_embedding(self, input_ids, attention_mask, kg_triplet=None, enable_reasoning=True):
        """Convenience method for KG embedding only"""
        return self.forward(input_ids, attention_mask, mode='kg',
                          kg_triplet=kg_triplet, enable_reasoning=enable_reasoning)

    def get_combined_embedding(self, input_ids, attention_mask, kg_triplet=None, enable_reasoning=True):
        """Convenience method for combined 512-dim embedding"""
        return self.forward(input_ids, attention_mask, mode='both',
                          kg_triplet=kg_triplet, enable_reasoning=enable_reasoning)


# Loss Functions for R-CoA v3

def infonce_loss(anchor, positive, temperature=0.07, use_in_batch_negatives=True,
                diversity_weight=0.1, entropy_weight=0.05,
                mu_weight=0.5, cov_weight=0.1, norm_weight=0.01):
    """
    InfoNCE loss with corrected anti-collapse regularization (v3 - FINAL)

    Key improvements:
    1. Pre-norm diversity penalty (post-norm std is structurally ~0.0625)
    2. μ penalty SQUARED for anisotropy (directly attacks mean vector norm)
    3. Covariance off-diagonal penalty (attacks dimensional collapse - top-5 ratio)
    4. Norm floor (prevents vanishing, no forced target)
    5. REMOVED entropy loss (was conflicting with InfoNCE!)
    6. SEPARATED weights per term (critical for tuning!)

    Prevents:
    - Representation collapse (all embeddings similar)
    - Anisotropy (embeddings align to single direction)
    - Dimensional collapse (effective rank reduction)
    - Degenerate solutions (repetition without meaning)

    Args:
        anchor: [batch_size, dim] - pre-normalized embeddings
        positive: [batch_size, dim] - pre-normalized embeddings
        temperature: Scaling temperature
        use_in_batch_negatives: Use all other samples as negatives
        diversity_weight: Weight for pre-norm std penalty (default: 0.05)
        entropy_weight: DEPRECATED (kept for compatibility, not used)
        mu_weight: Weight for anisotropy penalty (default: 0.5, highest!)
        cov_weight: Weight for covariance decorrelation (default: 0.1)
        norm_weight: Weight for norm floor (default: 0.01)

    Returns:
        loss: Scalar loss with anti-collapse terms
    """
    batch_size = anchor.size(0)

    # === PRE-NORM REGULARIZATION ===

    # 1. Pre-norm diversity: encourage high std before normalization
    std_anchor_prenorm = anchor.std(dim=0).mean()
    std_positive_prenorm = positive.std(dim=0).mean()
    diversity_penalty = -torch.log(std_anchor_prenorm + 1e-6) - torch.log(std_positive_prenorm + 1e-6)

    # 2. Norm floor: prevent vanishing (no fixed target, just lower bound)
    anchor_norms = torch.norm(anchor, p=2, dim=1)
    positive_norms = torch.norm(positive, p=2, dim=1)
    norm_floor = F.relu(0.5 - anchor_norms).mean() + F.relu(0.5 - positive_norms).mean()

    # Normalize embeddings for InfoNCE
    anchor_norm = F.normalize(anchor, p=2, dim=1)
    positive_norm = F.normalize(positive, p=2, dim=1)

    # Compute similarity matrix
    similarity = torch.matmul(anchor_norm, positive_norm.t()) / temperature  # [B, B]

    # Labels: diagonal elements are positives
    labels = torch.arange(batch_size, device=anchor_norm.device)

    # Standard InfoNCE loss
    infonce = F.cross_entropy(similarity, labels)

    # === POST-NORM REGULARIZATION ===

    # 3. μ penalty SQUARED: directly penalize anisotropy
    # Squared form gives stronger gradient when ||μ|| is high
    anchor_mean = anchor_norm.mean(dim=0)
    positive_mean = positive_norm.mean(dim=0)
    mu_penalty = anchor_mean.pow(2).sum() + positive_mean.pow(2).sum()

    # 4. Covariance off-diagonal penalty: attack dimensional collapse
    # Forces decorrelation between dimensions → increases effective rank
    # CRITICAL FIX: Compute on PRE-NORM embeddings + dimension scaling
    def cov_offdiag_penalty_prenorm(z):
        """
        Penalize off-diagonal covariance (Barlow Twins / VICReg style)

        Key improvements:
        - Computed on PRE-NORM embeddings (dimensional collapse is clearer)
        - Per-dim standardization (removes scale effects)
        - Dimension scaling (* d) to make gradient meaningful

        Why this fixes cov_penalty≈0:
        1. Post-norm embeddings are on unit sphere → limited variance
        2. Small batch (16) → covariance estimation noisy
        3. mean() over 65k elements → tiny values
        4. Dimension scaling makes gradient O(1) instead of O(1/d²)
        """
        # Center
        z = z - z.mean(dim=0, keepdim=True)

        # Per-dim standardization (optional but helps)
        z = z / (z.std(dim=0, keepdim=True) + 1e-4)

        # Covariance
        cov = torch.matmul(z.t(), z) / (z.size(0) - 1)

        # Off-diagonal
        off_diag = cov - torch.diag(torch.diag(cov))

        # Dimension scaling (CRITICAL!)
        # Without this: mean over d² elements → O(1/d²)
        # With this: O(1) gradient
        d = z.size(1)
        return off_diag.pow(2).mean() * d

    # Apply on PRE-NORM embeddings (before L2 normalization)
    cov_penalty = cov_offdiag_penalty_prenorm(anchor) + cov_offdiag_penalty_prenorm(positive)

    # Combined loss with SEPARATE weights per term (critical!)
    # Scale analysis: InfoNCE ~3-5, so total regularization should be ~0.5-2.0
    # NOTE: Removed entropy_loss - it was conflicting with InfoNCE!
    loss = (infonce
            + diversity_weight * diversity_penalty  # Pre-norm std (λ=0.05)
            + mu_weight * mu_penalty                # Anisotropy (λ=0.5, HIGHEST!)
            + cov_weight * cov_penalty              # Dimensional collapse (λ=0.1)
            + norm_weight * norm_floor)             # Norm floor (λ=0.01, safety)

    return loss


def transe_loss(head_emb, relation_emb, tail_emb, margin=1.0, norm=2,
                relation_reg_weight=0.01):
    """
    TransE loss with relation trivialization prevention

    Prevents:
    1. Relation collapse (r → 0)
    2. Embedding shrinkage (all embeddings → 0)
    3. Trivial solutions where h ≈ t regardless of r

    Args:
        head_emb: [batch_size, dim]
        relation_emb: [batch_size, dim]
        tail_emb: [batch_size, dim]
        margin: Margin for triplet loss
        norm: L1 or L2 norm
        relation_reg_weight: Weight for relation regularization (default: 0.01)

    Returns:
        loss: Scalar loss with anti-trivialization terms
    """
    # Normalize embeddings (prevent magnitude collapse)
    head_emb = F.normalize(head_emb, p=2, dim=1)
    tail_emb = F.normalize(tail_emb, p=2, dim=1)

    # Score: ||h + r - t||
    score = torch.norm(head_emb + relation_emb - tail_emb, p=norm, dim=1)

    # Standard TransE loss
    transe = score.mean()

    # === Anti-Trivialization Regularization ===

    # 1. Relation magnitude regularization
    # Prevent r → 0 by encouraging non-zero relation norms
    relation_norm = torch.norm(relation_emb, p=2, dim=1)
    relation_magnitude_loss = F.relu(0.5 - relation_norm).mean()  # Penalize if ||r|| < 0.5

    # 2. Relation diversity
    # Prevent all relations from collapsing to the same vector
    relation_std = relation_emb.std(dim=0).mean()
    relation_diversity_loss = -torch.log(relation_std + 1e-6)

    # 3. Anti-identity regularization
    # Prevent trivial solution where h ≈ t (relation does nothing)
    identity_score = torch.norm(head_emb - tail_emb, p=2, dim=1)
    identity_penalty = -torch.log(identity_score.mean() + 1e-6)  # Penalize if h ≈ t

    # Combined loss
    loss = transe + relation_reg_weight * (relation_magnitude_loss + relation_diversity_loss + identity_penalty)

    return loss


def transe_triplet_loss(head_emb, relation_emb, tail_pos_emb, tail_neg_emb, margin=1.0):
    """
    TransE with negative sampling (triplet margin loss)

    Args:
        head_emb: [batch_size, dim]
        relation_emb: [batch_size, dim]
        tail_pos_emb: [batch_size, dim] - positive tail
        tail_neg_emb: [batch_size, dim] - negative tail
        margin: Margin for triplet loss

    Returns:
        loss: Scalar loss
    """
    # Positive score: ||h + r - t+||
    pos_score = torch.norm(head_emb + relation_emb - tail_pos_emb, p=2, dim=1)

    # Negative score: ||h + r - t-||
    neg_score = torch.norm(head_emb + relation_emb - tail_neg_emb, p=2, dim=1)

    # Triplet margin loss: max(0, pos_score - neg_score + margin)
    loss = F.relu(pos_score - neg_score + margin).mean()

    return loss


def multihop_consistency_loss(kg_embeddings, reasoning_path_embeddings):
    """
    Multi-hop reasoning consistency loss

    Ensures consistency along reasoning paths: A → B → C

    Args:
        kg_embeddings: [batch_size, dim] - source embeddings
        reasoning_path_embeddings: [batch_size, dim] - target after reasoning

    Returns:
        loss: Scalar loss
    """
    # Cosine similarity loss
    similarity = F.cosine_similarity(kg_embeddings, reasoning_path_embeddings, dim=1)
    loss = 1 - similarity.mean()  # 1 - similarity (we want high similarity)

    return loss


# Model creation helper

def create_rcoa_v3_model(
    base_model_name: str = 'FacebookAI/xlm-roberta-large',
    projection_dim: int = 256,
    dropout: float = 0.1,
    freeze_encoder: bool = True,
    use_lora: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    num_relations: int = 5,
    enable_multihop: bool = True,
    num_reasoning_layers: int = 2,
    num_categories: Optional[int] = None
):
    """
    Create R-CoA v3 model with specified configuration

    Args:
        base_model_name: Base encoder model
        projection_dim: Dimension for each head (anchor and KG)
        dropout: Dropout rate
        freeze_encoder: Whether to freeze base encoder
        use_lora: Whether to use LoRA (only if freeze_encoder=True)
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        num_relations: Number of relation types for TransE
        enable_multihop: Enable multi-hop reasoning module
        num_reasoning_layers: Number of reasoning layers
        num_categories: Optional number of categories for prototypes

    Returns:
        model: RCoAv3Model instance
    """
    model = RCoAv3Model(
        base_model_name=base_model_name,
        projection_dim=projection_dim,
        dropout=dropout,
        use_layer_norm=True,
        freeze_encoder=freeze_encoder,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        num_relations=num_relations,
        enable_multihop=enable_multihop,
        num_reasoning_layers=num_reasoning_layers
    )

    if num_categories is not None:
        model.init_category_prototypes(num_categories)

    return model
