import torch
from typing import List, Dict
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class CrossEncoderReranker:
    """
    Applies a cross-encoder reranking mechanism based on a pre-trained language model
    to reorder candidate items by relevance to a query.
    """
    def __init__(self, model_name: str = "Alibaba-NLP/gte-reranker-modernbert-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
        )
        self.model.eval()

    def __call__(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """
        Applies a reranking mechanism to a list of candidate dictionaries based on the relevance
        scores determined by a pre-trained language model. The method processes pairs of input
        query and candidate cache keys, tokenizes them, and uses the model to compute
        relevance scores. These scores are then used to annotate the candidate items with
        additional information, including normalized distances, and the items are then returned
        in descending order based on their scores.
        """
        keys    = [candidate.get("cache_key") for candidate in candidates]
        queries = query * len(candidates)
        pairs   = list(zip(queries, keys))

        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)

        with torch.no_grad():
            outputs = self.model(**inputs, return_dict=True).logits.view(-1).float()

        probabilities = torch.sigmoid(outputs).numpy()
        scores = probabilities.tolist()

        reranked_candidates = [
            (
                {
                    **candidate,
                    "reranker_score": float(score),
                    "reranker_distance": 1 - float(score)
                }
            )
            for candidate, score in zip(candidates, scores)
        ]

        reranked_candidates.sort(key=lambda x: x["reranker_score"], reverse=True)
        return reranked_candidates
