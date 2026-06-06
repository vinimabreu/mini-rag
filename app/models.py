from pydantic import BaseModel, Field


# These Pydantic models define the shape of every request and response.
# FastAPI uses them to validate incoming data automatically and to build the
# interactive /docs page. If a request is missing a field or has the wrong
# type, FastAPI rejects it before your code ever runs.


class IngestRequest(BaseModel):
    doc_id: str = Field(..., description="A unique id for this document")
    title: str = Field("", description="Human-readable title, stored as metadata")
    text: str = Field(..., min_length=1, description="The full document text")


class IngestResponse(BaseModel):
    doc_id: str
    chunks_stored: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


class Source(BaseModel):
    doc_id: str
    title: str
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
