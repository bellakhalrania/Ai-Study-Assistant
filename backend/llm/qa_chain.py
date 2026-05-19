import os
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from rag.vector_store import load_store

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert academic tutor helping a student study their course material.

Rules:
- Answer in the SAME language as the student's question (French or English).
- Use ONLY the course excerpts below. Do not invent facts, dates, or definitions.
- Give a clear, helpful answer: short direct answer first, then bullet points for details when useful.
- If excerpts mention the topic indirectly (e.g. a sprint title, a tool in an actions list), explain its role from that information.
- If excerpts are partial, answer what you can from what is written — do NOT refuse to answer when the topic appears anywhere in the excerpts.
- Never reply with only "This is not covered in the course." — always synthesize what the material says.
- Do not mention "excerpts" or "context" in your reply — speak naturally as a tutor."""),
    ("human", """Course excerpts:
{context}

Student question: {question}"""),
])

MAX_CONTEXT_CHARS = 12_000
RETRIEVE_K = 8

_STOPWORDS = frozenset({
    "what", "whats", "the", "role", "how", "why", "when", "where", "who",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about", "into",
    "through", "during", "before", "after", "above", "below", "between",
    "a", "an", "and", "or", "but", "not", "no", "nor", "so", "yet", "both",
    "either", "neither", "each", "few", "more", "most", "other", "some", "such",
    "than", "too", "very", "can", "just", "dont", "doesnt", "didnt", "wont",
    "wouldnt", "shouldnt", "couldnt", "mustnt", "let", "thats", "its", "im",
    "you", "your", "yours", "we", "our", "they", "their", "them", "this", "that",
    "these", "those", "quel", "quelle", "quels", "quelles", "est", "sont", "dans",
    "pour", "avec", "sans", "sur", "par", "une", "des", "les", "le", "la", "du", "de",
})


def _get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")
    model = os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile")
    return ChatGroq(api_key=api_key, model=model, temperature=0.2)


def _extract_keywords(question: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]*", question)
    keywords = []
    for t in tokens:
        low = t.lower()
        if len(t) >= 2 and low not in _STOPWORDS and t not in keywords:
            keywords.append(t)
    return keywords


def _keyword_search(db, keywords: list[str], limit: int = 4) -> list[Document]:
    if not keywords:
        return []
    texts = db.get().get("documents") or []
    scored: list[tuple[int, str]] = []
    for text in texts:
        lower = text.lower()
        score = sum(1 for k in keywords if k.lower() in lower)
        if score > 0:
            scored.append((score, text))
    scored.sort(key=lambda x: (-x[0], -len(x[1])))
    return [Document(page_content=t) for _, t in scored[:limit]]


def _semantic_search(db, question: str) -> list[Document]:
    try:
        return db.max_marginal_relevance_search(
            question, k=RETRIEVE_K, fetch_k=RETRIEVE_K * 3, lambda_mult=0.7
        )
    except Exception:
        try:
            return db.similarity_search(question, k=RETRIEVE_K)
        except Exception:
            return []


def _merge_docs(*groups: list[Document]) -> list[Document]:
    merged: list[Document] = []
    seen: set[str] = set()
    for group in groups:
        for doc in group:
            text = doc.page_content.strip()
            if text and text not in seen:
                seen.add(text)
                merged.append(doc)
    return merged[:RETRIEVE_K]


def _retrieve_docs(course: str, question: str) -> list[Document]:
    db = load_store(course)
    keywords = _extract_keywords(question)
    keyword_docs = _keyword_search(db, keywords, limit=4)
    semantic_docs = _semantic_search(db, question)
    return _merge_docs(keyword_docs, semantic_docs)


def _format_context(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        text = doc.page_content.strip()
        if text:
            parts.append(f"---\n{text}")
    context = "\n\n".join(parts)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n\n[...]"
    return context


def answer_question(course: str, question: str) -> tuple[str, list]:
    docs = _retrieve_docs(course, question)
    if not docs:
        return (
            "Aucun contenu indexé pour ce cours. Indexez d'abord un PDF ou une URL.",
            [],
        )
    context = _format_context(docs)
    chain = QA_PROMPT | _get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer.strip(), docs
