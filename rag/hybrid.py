"""Hybrid retrieval: fuse vector and BM25 rankings with Reciprocal Rank Fusion (RRF)."""
from langchain_core.documents import Document


def rrf(rankings: list[list[Document]], k: int = 4, c: int = 60) -> list[Document]:
    scores, by_id = {}, {}
    for ranking in rankings:
        for pos, d in enumerate(ranking, start=1):
            key = (d.metadata["source"], d.metadata.get("chunk"))
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + pos)
            by_id[key] = d
    return [by_id[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


class HybridRetriever:
    def __init__(self, store, bm25, depth: int = 10):
        self.store, self.bm25, self.depth = store, bm25, depth

    def search(self, query: str, k: int = 4) -> list[Document]:
        return rrf([self.store.similarity_search(query, k=self.depth), self.bm25.search(query, k=self.depth)], k=k)
