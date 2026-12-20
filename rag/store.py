"""Load documents (Markdown, text, PDF), split them, and index them in a persistent Chroma store."""
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embeddings import get_embeddings

COLLECTION = "docs"


def load_documents(folder: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                                 metadata={"source": path.name, "page": 1}))
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            for i, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": path.name, "page": i}))
    return docs


def split(docs: list[Document], chunk_size: int = 500, overlap: int = 80) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, separators=["\n## ", "\n\n", "\n", ". ", " "])
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk"] = i
    return chunks


def open_store(persist_dir: str | Path | None) -> Chroma:
    settings = chromadb.config.Settings(anonymized_telemetry=False)
    client = (chromadb.PersistentClient(path=str(persist_dir), settings=settings) if persist_dir
              else chromadb.EphemeralClient(settings=settings))
    return Chroma(collection_name=COLLECTION, embedding_function=get_embeddings(), client=client,
                  collection_metadata={"hnsw:space": "cosine"})


def build_index(folder: str | Path, persist_dir: str | Path | None = ".chroma") -> tuple[Chroma, list[Document]]:
    chunks = split(load_documents(folder))
    store = open_store(persist_dir)
    existing = store.get()["ids"]
    if existing:  # rebuilds are idempotent: clear, then add
        store.delete(ids=existing)
    store.add_documents(chunks, ids=[f"c{c.metadata['chunk']}" for c in chunks])
    return store, chunks
