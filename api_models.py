from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    document_ids: Optional[List[str]] = Field(
        default=None,
        max_length=100
    )


class DocumentResponse(BaseModel):

    document_id: str

    filename: str

    sha256: str

    size_bytes: int

    uploaded_at: str


class UploadResponse(BaseModel):

    status: str

    document: DocumentResponse


class DeleteResponse(BaseModel):

    status: str

    document_id: str


class CitationResponse(BaseModel):

    citation_id: int

    document: str

    page_number: int

    chunk_id: str

    supporting_evidence: List[
        Dict[str, Any]
    ] = Field(default_factory=list)


class QuestionResponse(BaseModel):

    question: str

    answer: str

    status: str

    reason: Optional[str] = None

    llm_called: bool = False

    repaired: bool = False

    citations: List[CitationResponse] = Field(
        default_factory=list
    )

    performance: Dict[str, Any] = Field(
        default_factory=dict
    )

    security: Dict[str, Any] = Field(
        default_factory=dict
    )


class HealthResponse(BaseModel):

    status: str

    documents: int

    indexed_chunks: int