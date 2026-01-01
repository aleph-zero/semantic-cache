import faiss
import pandas as pd
from typing import Callable
from sentence_transformers import SentenceTransformer

class SemanticCache:
    def __init__(self, embedding_model: str = "all-mpnet-base-v2", dimensions = 768):
        self.encoder                = SentenceTransformer(embedding_model)
        self.faiss_index            = faiss.IndexFlatIP(dimensions)
        self.content_cache          = None
        self._spelling_corrector    = None
        self._reranker              = None
        self.cache_misses           = 0
        self.cache_hits             = 0

    def register_reranker(self, reranker: Callable[[str, list[dict]], list[dict]]):
        """
        Registers a reranker function.
        """
        if not callable(reranker):
            raise TypeError("Reranker must be callable")
        self._reranker = reranker

    def register_spelling_corrector(self, spelling_corrector: Callable[[str], str]):
        """
        Register a spelling corrector function.
        """
        if not callable(spelling_corrector):
            raise TypeError("Spelling corrector must be a callable")
        self._spelling_corrector = spelling_corrector

    def load(self, df: pd.DataFrame):
        """
        Initialize the cache from a dataframe
        """
        self.content_cache = df
        embeddings = self.encoder.encode(df["key"].tolist())
        faiss.normalize_L2(embeddings)
        self.faiss_index.add(embeddings)

    def add_entry(self, key: str, value: str):
        """
        Add a new entry to the cache
        """
        row = pd.DataFrame({"key": [key], "value": [value]})
        self.content_cache = pd.concat([self.content_cache, row], ignore_index=True)

        embeddings = self.encoder.encode([key])
        faiss.normalize_L2(embeddings)
        self.faiss_index.add(embeddings)

    def metrics(self) -> dict:
        """
        Report cache metrics
        """
        return {
            "content_cache_entries":    len(self.content_cache) if self.content_cache is not None else 0 ,
            "embeddings_cache_entries": self.faiss_index.ntotal,
            "cache_misses":             self.cache_misses,
            "cache_hits":               self.cache_hits
        }

    def rerank(self, query: str, results: list[dict]) -> list[dict]:
        """
        Call the registered reranker function to rescore the results.
        """
        if self._reranker is None:
            raise RuntimeError("Reranker not registered.")
        return self._reranker(query, results)

    def check_cache(self, query: str, threshold: float = 0.3, candidates=1) -> list[dict]:
        """
        Check the cache for entries similar to the given query, within a specified distance
        threshold, and return matching results.
        """
        original_query = query
        if self._spelling_corrector is not None:
            query = self._spelling_corrector(query)

        results = self._check_cache(query, threshold, candidates)
        if len(results) == 0 and self._spelling_corrector is not None:
            results = self._check_cache(original_query, threshold, candidates)

        if len(results) == 0:
            self.cache_misses += 1
        else:
            self.cache_hits += 1

        return results

    def _check_cache(self, query: str, threshold: float = 0.3, candidates=1) -> list[dict]:
        embedding = self.encoder.encode([query])
        faiss.normalize_L2(embedding)
        similarities, indices = self.faiss_index.search(embedding, candidates)

        results = []
        for i, idx in enumerate(indices[0]):
            distance = 1 - similarities[0][i]
            if distance <= threshold:
                results.append({
                    "user_query": query,
                    "cache_key": self.content_cache.iloc[idx]["key"],
                    "cache_value": self.content_cache.iloc[idx]["value"],
                    "index": idx,
                    "distance": float(distance),
                })

        return results
