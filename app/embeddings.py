from functools import lru_cache

from sentence_transformers import SentenceTransformer

from .config import settings


# An embedding turns a piece of text into a vector (a list of numbers) that
# captures its meaning, so texts about similar things land close together in
# that vector space. We compute them locally with a small open model, so this
# demo needs no paid embedding API.


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    # Loaded once and cached. The first call downloads the model (~80MB).
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    # normalize_embeddings=True makes cosine similarity behave nicely.
    vectors = _model().encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]


def embed_one(text: str) -> list[float]:
    return embed_texts([text])[0]
