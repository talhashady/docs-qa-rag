"""Embeddings: OpenAI when OPENAI_API_KEY is set, otherwise an offline hashing embedder.

The offline embedder is lexical (bag of words + bigrams, hashed into a fixed vector). It's weaker
than a neural model, but it needs no network, so the demo and the tests run anywhere.
"""
import hashlib
import math
import os
import re

from langchain_core.embeddings import Embeddings

TOKEN = re.compile(r"[a-z0-9][a-z0-9,.:]*[a-z0-9]|[a-z0-9]")
STOP = set("the a an and or of to in on for is are be by with at as it this that do does i my we our you your "
           "can how what when who which much many get gets am".split())


def tokens(text: str) -> list[str]:
    words = [w.strip(".,:") for w in TOKEN.findall(text.lower())]
    return [w for w in words if w and w not in STOP]


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = tokens(text)
        grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings() -> Embeddings:
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
    return HashingEmbeddings()
