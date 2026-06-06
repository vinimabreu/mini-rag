from .config import settings
from . import embeddings, vector_store, llm
from .models import Source


# The 'service layer': the actual RAG logic, wiring the other layers together.
# Routes call this; this calls embeddings, the vector store, and the LLM.


def _chunk(text: str) -> list[str]:
    """Split a long text into overlapping chunks.

    Why chunk: embeddings and LLM context windows work better on focused
    passages than on a whole document. Why overlap: if we cut exactly at a
    boundary we can split an idea in half, so each chunk repeats a little of
    the previous one to stay self-contained.
    """
    size, overlap = settings.chunk_size, settings.chunk_overlap
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def ingest(doc_id: str, title: str, text: str) -> int:
    chunks = _chunk(text)
    vectors = embeddings.embed_texts(chunks)
    ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "title": title} for _ in chunks]
    vector_store.add_chunks(ids, vectors, chunks, metadatas)
    return len(chunks)


def ask(question: str) -> tuple[str, list[Source]]:
    # 1. Embed the question with the SAME model used for the documents,
    #    otherwise the vectors are not comparable.
    q_vector = embeddings.embed_one(question)

    # 2. Retrieve the most similar chunks from the vector store.
    res = vector_store.query(q_vector, settings.top_k)

    documents = res["documents"][0]
    metadatas = res["metadatas"][0]
    distances = res["distances"][0]

    if not documents:
        return "No documents have been ingested yet.", []

    # 3. Build the context block we hand to Claude, and the source list.
    context_parts, sources = [], []
    for doc, meta, dist in zip(documents, metadatas, distances):
        label = meta["title"] or meta["doc_id"]
        context_parts.append(f"[{label}]\n{doc}")
        sources.append(
            Source(
                doc_id=meta["doc_id"],
                title=meta["title"],
                snippet=doc[:200],
                score=round(1 - dist, 4),  # cosine distance -> rough similarity
            )
        )
    context = "\n\n".join(context_parts)

    # 4. Ask Claude to answer using only that context.
    answer = llm.answer_from_context(question, context)
    return answer, sources
