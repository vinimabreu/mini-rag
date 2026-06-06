from fastapi import FastAPI

from . import rag
from .models import IngestRequest, IngestResponse, AskRequest, AskResponse


# The 'route layer': HTTP endpoints only. Each one validates its input via the
# Pydantic models and delegates to the service layer. No business logic here,
# which keeps the API surface easy to read and the logic easy to test.

app = FastAPI(title="Mini RAG", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    n = rag.ingest(req.doc_id, req.title, req.text)
    return IngestResponse(doc_id=req.doc_id, chunks_stored=n)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    answer, sources = rag.ask(req.question)
    return AskResponse(answer=answer, sources=sources)
