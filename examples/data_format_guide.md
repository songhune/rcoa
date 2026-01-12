# Data Format Guide

R-CoA supports flexible data formats for various use cases. The model learns embeddings from pairs of related texts.

## Basic Format

### Minimum Required Fields

```jsonl
{"text1": "First text", "text2": "Related text"}
```

The field names can be anything - the training script uses:
- First text field: Source text
- Second text field: Target/similar text

## Common Use Cases

### 1. Cross-lingual Alignment

**Chinese-Korean translation pairs:**
```jsonl
{"chinese": "天地玄黃，宇宙洪荒。", "korean": "천지는 검고 누렇고, 우주는 넓고 거칠다."}
```

**English-French translation:**
```jsonl
{"en": "The quick brown fox", "fr": "Le rapide renard brun"}
```

### 2. Semantic Similarity (Same Language)

**Question-Answer pairs:**
```jsonl
{"question": "What is machine learning?", "answer": "Machine learning is a subset of AI that learns from data."}
```

**Document-Summary pairs:**
```jsonl
{"document": "Long article text here...", "summary": "Brief summary here..."}
```

**Paraphrase pairs:**
```jsonl
{"original": "The cat sat on the mat", "paraphrase": "A feline rested on the floor covering"}
```

### 3. Domain-Specific Pairs

**Medical: Symptom-Diagnosis:**
```jsonl
{"symptoms": "fever, cough, fatigue", "diagnosis": "Common cold or flu"}
```

**Legal: Case-Precedent:**
```jsonl
{"case_description": "Contract dispute involving...", "relevant_precedent": "Smith v. Jones established..."}
```

**Code: Problem-Solution:**
```jsonl
{"problem": "How to reverse a string in Python?", "solution": "def reverse(s): return s[::-1]"}
```

## Advanced Format with Metadata

### With Category/Labels

```jsonl
{
  "text1": "First text",
  "text2": "Related text",
  "category": "philosophy",
  "metadata": {
    "source": "Book Title",
    "year": 2020,
    "author": "Author Name"
  }
}
```

### With Knowledge Graph Relations

For Stage 2 training (TransE), you can include entity relations:

```jsonl
{
  "text1": "Entity A description",
  "text2": "Entity B description",
  "relation": "IS_RELATED_TO",
  "metadata": {
    "relation_type": "semantic_similarity",
    "confidence": 0.95
  }
}
```

## Configuration Mapping

In your `config.yaml`, specify which fields to use:

```yaml
data:
  train_path: data/train.jsonl
  text1_field: "chinese"      # Field name for first text
  text2_field: "korean"       # Field name for second text
  metadata_fields:            # Optional metadata to extract
    - "category"
    - "year"
```

## Data Preparation Tips

### 1. Parallel Corpus (Cross-lingual)

If you have parallel sentences:
```python
# From separate files
with open('source.txt') as f1, open('target.txt') as f2:
    for src, tgt in zip(f1, f2):
        json.dump({"source": src.strip(), "target": tgt.strip()}, outfile)
```

### 2. Similarity Pairs

If you have document embeddings and want to find similar pairs:
```python
from sklearn.metrics.pairwise import cosine_similarity

# Find top-k similar documents
similarities = cosine_similarity(embeddings)
for i, row in enumerate(similarities):
    similar_idx = row.argsort()[-5:][::-1]  # Top 5
    for j in similar_idx[1:]:  # Skip self
        json.dump({"text1": docs[i], "text2": docs[j]}, outfile)
```

### 3. From Labeled Dataset

If you have classification labels, create pairs with same label:
```python
from collections import defaultdict

label_to_docs = defaultdict(list)
for doc, label in dataset:
    label_to_docs[label].append(doc)

# Create pairs within same category
for label, docs in label_to_docs.items():
    for i, doc1 in enumerate(docs):
        for doc2 in docs[i+1:]:
            json.dump({
                "text1": doc1,
                "text2": doc2,
                "label": label
            }, outfile)
```

## Validation

After creating your dataset, validate it:

```python
import json

# Check format
with open('data/train.jsonl') as f:
    sample = json.loads(f.readline())
    print("Fields:", sample.keys())
    print("Sample:", sample)

# Check statistics
texts = []
with open('data/train.jsonl') as f:
    for line in f:
        data = json.loads(line)
        texts.append(len(data['text1']))
        texts.append(len(data['text2']))

print(f"Avg length: {sum(texts)/len(texts):.1f}")
print(f"Min/Max: {min(texts)}/{max(texts)}")
```

## File Organization

```
data/
├── train.jsonl          # Training pairs
├── val.jsonl            # Validation pairs
├── test.jsonl           # Test pairs
├── kg_triplets.json     # Optional: KG triplets for Stage 2
└── relation_vocab.json  # Optional: Relation types
```

## Minimum Dataset Size

- **Small**: 1,000-10,000 pairs (fine-tuning pretrained model)
- **Medium**: 10,000-100,000 pairs (good domain adaptation)
- **Large**: 100,000+ pairs (comprehensive training)

## Quality Tips

1. **Balanced pairs**: Ensure diverse examples across categories
2. **Clean data**: Remove duplicates and low-quality pairs
3. **Length distribution**: Mix of short and long texts
4. **Hard negatives**: Include challenging similar-but-different pairs

For more examples, see [sample_data.jsonl](sample_data.jsonl).
