"""Answer questions from the indexed documents, with citations, and say so when the answer isn't there."""
import os

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. Cite every fact like [source]. "
     "If the context doesn't contain the answer, reply exactly: \"I couldn't find that in the documents.\"\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)


def answer(question: str, retriever_docs: list[Document]) -> dict:
    sources = sorted({d.metadata["source"] for d in retriever_docs})
    if not retriever_docs:
        return {"answer": "I couldn't find that in the documents.", "sources": []}
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=os.getenv("CHAT_MODEL", "gpt-4o-mini"), temperature=0)
        chain = PROMPT | llm | StrOutputParser()
        text = chain.invoke({"context": format_context(retriever_docs), "question": question})
        return {"answer": text, "sources": sources}
    # Offline mode: no LLM, so return the best passage itself, cited (extractive answer).
    top = retriever_docs[0]
    return {"answer": f"{top.page_content.strip()} [{top.metadata['source']}]", "sources": sources}
