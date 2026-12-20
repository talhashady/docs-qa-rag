"""Command line: index a folder, ask questions, or evaluate retrieval against the BM25 baseline.

    python -m rag.cli index sample_docs
    python -m rag.cli ask "How many days of annual leave do I get?"
    python -m rag.cli eval eval_set.json --docs sample_docs
"""
import argparse
import json
import os

from langchain_core.documents import Document

from .baseline import BM25
from .hybrid import HybridRetriever
from .evaluate import evaluate
from .qa import answer
from .store import build_index, open_store


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index"); p.add_argument("folder"); p.add_argument("--db", default=".chroma")
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("--db", default=".chroma")
    p.add_argument("-k", type=int, default=4)
    p = sub.add_parser("eval"); p.add_argument("eval_file"); p.add_argument("--docs", default="sample_docs")
    p.add_argument("-k", type=int, default=3)
    a = ap.parse_args(argv)

    if a.cmd == "index":
        _, chunks = build_index(a.folder, a.db)
        print(f"Indexed {len(chunks)} chunks from {a.folder} into {a.db}")
    elif a.cmd == "ask":
        store = open_store(a.db)
        chunks = [Document(page_content=t, metadata=m) for t, m in
                  zip(*(lambda g: (g["documents"], g["metadatas"]))(store.get()))]
        # Offline (hashing) embeddings lost to BM25 in our eval, so offline mode uses BM25 alone.
        retriever = HybridRetriever(store, BM25(chunks)) if os.getenv("OPENAI_API_KEY") else BM25(chunks)
        docs = retriever.search(a.question, k=a.k)
        out = answer(a.question, docs)
        print(out["answer"]); print("Sources:", ", ".join(out["sources"]) or "none")
    else:
        store, chunks = build_index(a.docs, None)
        report = evaluate(json.load(open(a.eval_file)), store, BM25(chunks), k=a.k)
        print(json.dumps(report["summary"], indent=2))
        for miss in report["misses"]:
            print("MISS", miss)


if __name__ == "__main__":
    main()
