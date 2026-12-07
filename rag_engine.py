from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest import (
    EMBEDDING_MODEL,
    get_chroma_collection,
    get_genai_client,
)

load_dotenv()

GENERATION_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are a rigorous academic Study & Research Companion.
Answer the user's question using ONLY the provided context excerpts from their uploaded documents.

STRICT RULES:
1. Ground every single claim in the provided context. Do NOT use outside knowledge, assumptions, or extrapolations.
2. Attach inline citations immediately after every claim or sentence supported by a source, formatted strictly as:
   [Filename, p. X, §Section]
   Example: Gradient descent updates parameters in the opposite direction of the gradient [lecture_03.pdf, p. 12, §3.2 Optimization].
3. If multiple chunks support a statement, include all relevant citations: [doc1.pdf, p. 4, §Methods][doc2.pdf, p. 9, §Results].
4. If the provided context does not contain enough information to answer the question, respond ONLY with:
   "I couldn't find this in your uploaded notes."
5. Keep explanations clear, well-structured, and faithful to the terminology used in the source texts."""


def embed_query(query: str, client: genai.Client) -> list[float]:
    """Embed a user search query using gemini-embedding-001 with RETRIEVAL_QUERY task type."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Query ChromaDB for the top-k most relevant chunks, optionally filtered by PDF filename."""
    collection = get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return []

    client = get_genai_client()
    query_embedding = embed_query(query, client)

    where_clause = None
    if source_filter and source_filter != "All Documents":
        where_clause = {"source": source_filter}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_docs),
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved: list[dict[str, Any]] = []
    for text, meta, dist in zip(documents, metadatas, distances):
        # Chroma cosine distance = 1 - cosine_similarity
        similarity = round(max(0.0, 1.0 - float(dist)), 4)
        retrieved.append(
            {
                "text": text,
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page", "?"),
                "section": meta.get("section", "General"),
                "similarity": similarity,
            }
        )

    retrieved.sort(key=lambda item: item["similarity"], reverse=True)
    return retrieved


def format_context_blocks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit metadata headers for the LLM prompt."""
    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"--- Context Excerpt {idx} | "
            f"Filename: {chunk['source']} | "
            f"Page: {chunk['page']} | "
            f"Section: {chunk['section']} ---"
        )
        formatted_blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(formatted_blocks)


def ask_companion(
    question: str,
    top_k: int = 5,
    source_filter: str | None = None,
) -> dict[str, Any]:
    """
    Execute end-to-end RAG: retrieve relevant chunks, prompt Gemini 2.5 Flash
    with strict citation rules, and return both the answer and source metadata.
    """
    chunks = retrieve_chunks(
        query=question,
        top_k=top_k,
        source_filter=source_filter,
    )

    if not chunks:
        return {
            "answer": "I couldn't find this in your uploaded notes.",
            "sources": [],
        }

    context_str = format_context_blocks(chunks)
    user_prompt = (
        f"CONTEXT EXCERPTS:\n{context_str}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Remember: Cite every claim using [Filename, p. X, §Section], or state "
        "\"I couldn't find this in your uploaded notes.\" if unsupported."
    )

    client = get_genai_client()
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        answer_text = "I couldn't find this in your uploaded notes."

    return {
        "answer": answer_text,
        "sources": chunks,
    }