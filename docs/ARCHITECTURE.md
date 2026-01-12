# R-CoA Architecture

## Overview

R-CoA (Relation-aware Chain-of-Alignment) implements a dual-space embedding architecture that combines semantic alignment with knowledge graph-based relational reasoning.

## Architecture Diagram

```
Input Text
    ↓
┌─────────────────────┐
│  XLM-RoBERTa        │ ← Frozen base model
│  (with LoRA)        │    (optional LoRA fine-tuning)
└─────────────────────┘
    ↓ [CLS] token
    ↓ (768-dim)
    ↓
┌───────────┴───────────┐
│                       │
│  Dual Projection      │
│                       │
├───────────┬───────────┤
│           │           │
▼           ▼           ▼
Anchor      KG Head
Head        (256-dim)
(256-dim)   ↓
↓           TransE
InfoNCE     Loss
Loss        ↓
↓           │
└─────┬─────┘
      │
      ▼
   Concat
  (512-dim)
      ↓
  Downstream
   Tasks
```

## Components

### 1. Base Encoder

**Purpose**: Extract contextual representations from input text

**Implementation**:
- Default: XLM-RoBERTa-large (frozen)
- Can use any HuggingFace transformer model
- Optional LoRA fine-tuning for domain adaptation

**Output**: 768-dimensional CLS token embedding

### 2. Anchor Head

**Purpose**: Cross-lingual/semantic alignment

**Architecture**:
```python
anchor_head = nn.Sequential(
    nn.Linear(768, 512),
    nn.GELU(),
    nn.Dropout(0.1),
    nn.LayerNorm(512),
    nn.Linear(512, 256)
)
```

**Loss**: InfoNCE (Contrastive Learning)
```python
sim = cosine_similarity(anchor, positive)  # High
neg_sim = cosine_similarity(anchor, negatives)  # Low
loss = -log(exp(sim/τ) / (exp(sim/τ) + Σexp(neg_sim/τ)))
```

**Training Focus**:
- Stage 1: Pre-train anchor head only
- Learn general semantic similarity
- Cross-lingual alignment if using parallel data

### 3. KG Head

**Purpose**: Knowledge graph relational reasoning

**Architecture**:
```python
kg_head = nn.Sequential(
    nn.Linear(768, 512),
    nn.GELU(),
    nn.Dropout(0.1),
    nn.LayerNorm(512),
    nn.Linear(512, 256)
)
```

**Loss**: TransE (Translation-based)
```python
# For triplet (head, relation, tail)
h = kg_head(head_text)
r = relation_embedding[rel_type]
t = kg_head(tail_text)

# TransE: h + r ≈ t
loss = max(0, margin + ||h + r - t||² - ||h + r - t_neg||²)
```

**Training Focus**:
- Stage 2: Train KG head only (anchor frozen)
- Learn structured knowledge relations
- Support multi-hop reasoning

### 4. Relation Embeddings

**Purpose**: Represent different types of relations

**Common Relations**:
- `HAS_CATEGORY`: Entity → Category
- `HAS_SOURCE`: Text → Source document
- `HAS_YEAR`: Entity → Time period
- `SIMILAR_TO`: Entity ↔ Entity
- Custom relations for your domain

**Implementation**:
```python
relation_embeddings = nn.Embedding(num_relations, 256)
```

### 5. Multi-hop Reasoning (Optional)

**Purpose**: Enable reasoning through relation chains

**Architecture**:
```python
class RelationAttention(nn.Module):
    def __init__(self, dim=256, num_heads=4):
        self.attention = nn.MultiheadAttention(dim, num_heads)
        self.ffn = nn.Sequential(...)

    def forward(self, x, relation_context):
        # Attend to relation chains
        attn_out = self.attention(x, relation_context, relation_context)
        return self.norm(x + attn_out)
```

**Use Case**: A → r1 → B → r2 → C reasoning

## Training Pipeline

### Stage 1: Anchor Head Pre-training

**Goal**: Learn cross-lingual/semantic alignment

**Configuration**:
```yaml
stage: 1
freeze_kg_head: true
loss_weights:
  infonce: 1.0
  transe: 0.0
epochs: 3
learning_rate: 2e-5
```

**Convergence**:
- Loss: 2.5 → 0.5
- Separation metric: 0.01 → 0.10+

### Stage 2: KG Head Training

**Goal**: Learn relational structure

**Configuration**:
```yaml
stage: 2
freeze_anchor_head: true
load_anchor_checkpoint: checkpoints/stage_1_anchor
loss_weights:
  infonce: 0.0
  transe: 1.0
epochs: 3
learning_rate: 2e-5
```

**Convergence**:
- Loss: 3.5 → 0.3
- May converge quickly (use early stopping)

### Stage 3: Joint Fine-tuning

**Goal**: Harmonize both heads

**Configuration**:
```yaml
stage: 3
load_anchor_checkpoint: checkpoints/stage_1_anchor
load_kg_checkpoint: checkpoints/stage_2_kg
loss_weights:
  infonce: 1.0
  transe: 1.0
  multihop: 0.1  # Optional
  forget: 0.01   # Anti-catastrophic forgetting
epochs: 2
learning_rate: 5e-6  # Lower LR!
```

**Result**: Final 512-dim representation

## Loss Functions

### InfoNCE Loss

```python
def infonce_loss(anchor, positive, negatives, temperature=0.1):
    """
    Contrastive loss for semantic alignment

    Args:
        anchor: [batch_size, dim]
        positive: [batch_size, dim]
        negatives: [batch_size, num_neg, dim]
    """
    # Normalize
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)

    # Positive similarity
    pos_sim = (anchor * positive).sum(dim=-1) / temperature

    # Negative similarities
    neg_sim = torch.bmm(negatives, anchor.unsqueeze(-1)).squeeze(-1) / temperature

    # InfoNCE
    logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)
    labels = torch.zeros(batch_size, dtype=torch.long)

    return F.cross_entropy(logits, labels)
```

### TransE Loss

```python
def transe_loss(head, relation, tail, neg_tail, margin=1.0):
    """
    Translation-based loss for KG triplets

    Args:
        head: [batch_size, dim]
        relation: [batch_size, dim]
        tail: [batch_size, dim]
        neg_tail: [batch_size, dim]
    """
    # Positive score: h + r ≈ t
    pos_score = torch.norm(head + relation - tail, p=2, dim=-1)

    # Negative score: h + r ≉ t_neg
    neg_score = torch.norm(head + relation - neg_tail, p=2, dim=-1)

    # Margin ranking loss
    loss = F.relu(margin + pos_score - neg_score)

    return loss.mean()
```

## Key Design Decisions

### Why Frozen Encoder?

**Pros**:
- Faster training
- Less memory
- Prevents catastrophic forgetting
- Leverages pretrained knowledge

**Cons**:
- Less adaptable to new domains
- May not capture domain-specific patterns

**Solution**: Use LoRA for selective fine-tuning

### Why Separate Heads?

**Alternative**: Single shared projection

**Problem**: Conflicting objectives
- InfoNCE: Maximize similarity for semantically similar
- TransE: Learn structured offsets (h + r = t)

**Solution**: Separate heads, concatenate for downstream

### Why Staged Training?

**Alternative**: Joint training from start

**Problem**: Loss imbalance
- InfoNCE converges slower
- TransE may dominate early

**Solution**: Pre-train each head separately, then fine-tune jointly

## Model Variants

### Anchor-Only (Baseline)

For pure semantic similarity without KG:

```python
model = create_rcoa_v3_model(enable_kg_head=False)
```

### KG-Only (Ablation)

For pure relational reasoning:

```python
model = create_rcoa_v3_model(enable_anchor_head=False)
```

### Full (Default)

Both heads for comprehensive representation:

```python
model = create_rcoa_v3_model()
```

## Performance Characteristics

### Memory Usage

| Component | Parameters | Memory (fp32) | Memory (fp16) |
|-----------|------------|---------------|---------------|
| XLM-R-large | 560M | 2.2GB | 1.1GB |
| Anchor Head | 0.4M | 1.6MB | 0.8MB |
| KG Head | 0.4M | 1.6MB | 0.8MB |
| Relations (100) | 0.025M | 0.1MB | 0.05MB |
| **Total** | **561M** | **~2.2GB** | **~1.1GB** |

### Training Time

On 8× H100 GPUs, batch_size=32:

- Stage 1: ~1.5 hours (4M samples, 3 epochs)
- Stage 2: ~1.0 hours (converges quickly)
- Stage 3: ~1.7 hours (2 epochs, careful tuning)
- **Total**: ~4.2 hours

### Inference Speed

Single GPU (V100):
- Encoding: ~1000 sentences/sec
- Retrieval (10K corpus): ~0.5 sec

## Extensions

### Add Custom Relations

```python
# Define new relations
relations = {
    "AUTHORED_BY": 0,
    "PUBLISHED_IN": 1,
    "CITES": 2,
}

# Update model
model.relation_embeddings = nn.Embedding(len(relations), 256)
```

### Multi-modal Extension

```python
# Add image encoder
image_encoder = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
image_projection = nn.Linear(512, 256)

# Combine with text
combined = torch.cat([text_emb, image_emb], dim=-1)
```

## References

- InfoNCE: [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)
- TransE: [Translating Embeddings for Modeling Multi-relational Data](https://papers.nips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html)
- LoRA: [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
