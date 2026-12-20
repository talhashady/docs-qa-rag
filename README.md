# Docs Q&A with RAG, measured against a baseline

Ask questions about a folder of company documents (Markdown, text or PDF) and get answers **with citations**, built with **LangChain + ChromaDB**. The part I care most about: **every retriever is scored against a BM25 keyword baseline**, so it's clear whether the "AI" part is actually helping.

```
$ python -m rag.cli index sample_docs
Indexed 9 chunks from sample_docs into .chroma
$ python -m rag.cli ask "What is the hotel budget per night in Lahore?"
... Hotel stays are capped at PKR 25,000 per night in Karachi, Lahore and Islamabad ... [expense_policy.md]
Sources: expense_policy.md
```

## How it works
```mermaid
flowchart LR
    D[Docs: md / txt / pdf] --> S[Split into ~500-char chunks<br/>by section headings]
    S --> E[Embeddings<br/>OpenAI or offline hashing]
    E --> C[(ChromaDB)]
    Q[Question] --> R{Retriever}
    C --> R
    S --> B[BM25 index] --> R
    R -->|vector, BM25, or hybrid RRF| L[LLM answers ONLY from context, cites sources<br/>or says it couldn't find it]
```
- **Chunking** splits on `##` headings first, so a chunk is usually one policy section.
- **Retrievers:** vector (Chroma, cosine), BM25 keyword baseline, and **hybrid** (Reciprocal Rank Fusion of both).
- **Grounded answers:** the prompt forces citations and an explicit "I couldn't find that" instead of guessing. Without an API key it answers extractively (returns the best passage, cited), so everything runs offline.

## Evaluation
`eval_set.json` has 14 questions, written in plain words that often differ from the documents' wording ("vacation days" vs "annual leave"). A hit counts only if a retrieved chunk **from the right file contains the actual answer**.

```
python -m rag.cli eval eval_set.json -k 3
```

Results in offline mode (hashing embeddings, no API key):

| Retriever | Hit rate @1 | Hit rate @3 | MRR @3 |
|---|---|---|---|
| BM25 baseline | **0.857** | **1.000** | **0.929** |
| Vector (hashing embeddings) | 0.714 | 0.857 | 0.786 |
| Hybrid (RRF) | 0.714 | 0.929 | 0.821 |

**What this shows:** the offline embedder is just hashed words, so it can't understand meaning, and it **loses to plain BM25**. Fusing it in (hybrid) doesn't help either. So offline `ask` uses BM25 alone, and switches to hybrid only when real embeddings are configured. With `OPENAI_API_KEY` set, the same command compares OpenAI embeddings on equal terms. That's the comparison to run before claiming vector search helps.

## Run it
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # 8 tests, offline
python -m rag.cli index path/to/your/docs
python -m rag.cli ask "your question"
# Optional: export OPENAI_API_KEY=... for neural embeddings + LLM answers
```

## Layout
```
rag/store.py       load (md/txt/pdf), split, index in Chroma
rag/embeddings.py  OpenAI or offline hashing embeddings
rag/baseline.py    BM25
rag/hybrid.py      Reciprocal Rank Fusion
rag/qa.py          grounded, cited answers
rag/evaluate.py    hit rate@k and MRR per retriever
```

MIT © Muhammad Talha. Built with help from Claude Code. Sample documents describe a fictional company.
