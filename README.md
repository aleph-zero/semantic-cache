# Semantic Cache

A semantic caching system that uses vector embeddings to find semantically similar queries. Instead of exact string matching, it finds cached responses for queries that have similar meaning.

## Overview

This project implements a semantic cache using:

- **FAISS** for fast similarity search over embeddings
- **SentenceTransformers** for generating query embeddings
- **Cross-encoder reranking** to improve result accuracy when multiple candidates match
- **Spell checking** to handle typos in user queries

## Components

### SemanticCache

The core cache implementation that:
- Encodes queries using a sentence transformer model (`all-mpnet-base-v2`)
- Stores embeddings in a FAISS index for fast nearest-neighbor search
- Returns cached values when a query is semantically similar (within a distance threshold)

### CrossEncoderReranker

When multiple cache entries match a query, the cross-encoder reranker scores each candidate more precisely using a transformer model (`Alibaba-NLP/gte-reranker-modernbert-base`). This provides better ranking than embedding similarity alone.

### SpellingCorrector

Pre-processes queries to fix common misspellings before searching the cache, improving hit rates for queries with typos.

## Installation

Requires Python 3.13+.

```bash
uv sync
```

## Usage

```bash
uv run python main.py
```

### Basic API

```python
from semantic_cache import SemanticCache

cache = SemanticCache()

# Load initial data
cache.load(dataframe_with_key_value_columns)

# Add entries dynamically
cache.add_entry("How do I reset my password?", "Go to Settings > Security > Reset Password")

# Query the cache
results = cache.check_cache("How can I change my password?", threshold=0.3, candidates=3)
```

### With Reranking and Spell Correction

```python
from semantic_cache import SemanticCache
from cross_encoder_reranker import CrossEncoderReranker
from spelling_corrector import SpellingCorrector

cache = SemanticCache()
cache.register_reranker(CrossEncoderReranker())
cache.register_spelling_corrector(SpellingCorrector())

cache.load(data)

# Query with spell correction applied automatically
results = cache.check_cache("How do I fil my taxes?", threshold=0.3, candidates=3)

# Rerank multiple results
if len(results) > 1:
    results = cache.rerank(query, results)
```

## Data Format

Cache data is stored in JSON format:

```json
{
  "entries": [
    {
      "key": "How do I file my taxes?",
      "value": "Gather your income documents..."
    }
  ]
}
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `embedding_model` | `all-mpnet-base-v2` | SentenceTransformer model for embeddings |
| `dimensions` | `768` | Embedding vector dimensions |
| `threshold` | `0.3` | Maximum distance for a cache hit |
| `candidates` | `1` | Number of candidates to return |