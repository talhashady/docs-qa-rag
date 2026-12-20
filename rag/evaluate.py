"""Retrieval evaluation: hit rate@k and MRR for the vector retriever vs the BM25 baseline."""


def _rank(docs, case):
    """Rank of the first chunk from the right file that actually contains the answer text."""
    for i, d in enumerate(docs, start=1):
        if d.metadata["source"] == case["source"] and case["answer_has"].lower() in d.page_content.lower():
            return i
    return None


def evaluate(cases: list[dict], store, bm25, k: int = 3) -> dict:
    from .hybrid import HybridRetriever
    hybrid = HybridRetriever(store, bm25)
    res = {"vector": [], "bm25": [], "hybrid": []}
    misses = []
    for c in cases:
        v = _rank(store.similarity_search(c["q"], k=k), c)
        b = _rank(bm25.search(c["q"], k=k), c)
        h = _rank(hybrid.search(c["q"], k=k), c)
        res["vector"].append(v); res["bm25"].append(b); res["hybrid"].append(h)
        if None in (v, b, h):
            misses.append({"q": c["q"], "vector": v, "bm25": b, "hybrid": h})

    def summarise(ranks):
        n = len(ranks)
        return {"hit_rate@k": round(sum(r is not None for r in ranks) / n, 3),
                "mrr": round(sum(1 / r for r in ranks if r) / n, 3)}

    return {"summary": {"k": k, "cases": len(cases), "vector": summarise(res["vector"]),
                        "bm25_baseline": summarise(res["bm25"]), "hybrid": summarise(res["hybrid"])}, "misses": misses}
