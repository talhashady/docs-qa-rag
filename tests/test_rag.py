import json
from pathlib import Path

import pytest

from rag.baseline import BM25
from rag.embeddings import HashingEmbeddings, tokens
from rag.evaluate import evaluate
from rag.hybrid import rrf
from rag.qa import answer
from rag.store import build_index, load_documents, split

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "sample_docs"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture(scope="module")
def index():
    return build_index(DOCS, None)


def test_load_and_split_keep_sources():
    docs = load_documents(DOCS)
    assert {d.metadata["source"] for d in docs} == {"employee_handbook.md", "it_security_policy.md", "expense_policy.md"}
    chunks = split(docs)
    assert len(chunks) > len(docs) and all(len(c.page_content) <= 500 for c in chunks)


def test_hashing_embeddings_are_normalised_and_similar_for_overlap():
    e = HashingEmbeddings(dim=256)
    a, b, c = e.embed_query("annual leave days"), e.embed_query("days of annual leave"), e.embed_query("hotel budget")
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert abs(dot(a, a) - 1) < 1e-9
    assert dot(a, b) > dot(a, c)


def test_tokens_drop_stopwords_keep_numbers():
    assert tokens("What is the PKR 5,000 allowance?") == ["pkr", "5,000", "allowance"]


def test_bm25_finds_answer_chunk(index):
    _, chunks = index
    top = BM25(chunks).search("minimum password length", k=1)[0]
    assert "14 characters" in top.page_content


def test_vector_store_retrieves(index):
    store, _ = index
    hits = store.similarity_search("annual leave per year", k=3)
    assert any("20 days of annual leave" in h.page_content for h in hits)


def test_rrf_rewards_agreement(index):
    _, chunks = index
    a, b, c = chunks[0], chunks[1], chunks[2]
    fused = rrf([[a, b], [b, c]], k=3)
    assert fused[0] is b


def test_evaluation_report_shape_and_baseline_floor(index):
    store, chunks = index
    cases = json.loads((ROOT / "eval_set.json").read_text())
    rep = evaluate(cases, store, BM25(chunks), k=3)["summary"]
    assert rep["cases"] == len(cases)
    assert rep["bm25_baseline"]["hit_rate@k"] >= 0.9   # regression guard on the baseline
    for m in ("vector", "bm25_baseline", "hybrid"):
        assert 0 <= rep[m]["mrr"] <= rep[m]["hit_rate@k"] <= 1


def test_offline_answer_is_cited_and_empty_context_refuses(index):
    _, chunks = index
    docs = BM25(chunks).search("hotel budget per night in Lahore", k=2)
    out = answer("hotel budget Lahore?", docs)
    assert "25,000" in out["answer"] and "[expense_policy.md]" in out["answer"]
    assert answer("anything", [])["answer"].startswith("I couldn't find")
