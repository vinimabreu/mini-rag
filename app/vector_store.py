import chromadb

from .config import settings


# Thin wrapper around Chroma, our vector database. This is the 'repository'
# layer: the rest of the app talks to this module, never to Chroma directly.
# That means swapping Chroma for Pinecone later touches only this one file.


_client = chromadb.PersistentClient(path=settings.chroma_path)
# "cosine" space matches our normalized embeddings, so distance 0 = identical.
_collection = _client.get_or_create_collection(
    name=settings.collection_name,
    metadata={"hnsw:space": "cosine"},
)


def add_chunks(ids, embeddings, documents, metadatas):
    _collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def query(query_embedding, top_k):
    return _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
