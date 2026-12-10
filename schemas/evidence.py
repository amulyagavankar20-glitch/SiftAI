from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    query: str = Field(min_length=1, description="Focused research search query.")
    max_results: int = Field(default=5, ge=1, le=8)
    recency_days: Optional[int] = Field(default=None, ge=1)
    allowed_domains: Optional[List[str]] = None


class PageFetchInput(BaseModel):
    url: str = Field(min_length=1, description="HTTP(S) URL to fetch.")


class PDFParseInput(BaseModel):
    url_or_path: str = Field(min_length=1, description="PDF URL or local path.")


class ClaimRecord(BaseModel):
    """A single source-backed claim with an exact supporting quote."""

    id: Optional[str] = None
    claim: str = Field(min_length=1)
    quote: str = Field(min_length=1, description="Exact contiguous span copied from the source.")
    source_url: str = Field(min_length=1)
    source_id: Optional[str] = None
    publication_date: Optional[str] = "Unknown"
    methodology: Optional[str] = "N/A"
    sample_size_or_dataset: Optional[str] = "N/A"
    limitations: Optional[str] = "N/A"
    confidence: Literal["high", "medium", "low"] = "medium"
    verified: bool = False
    verification_note: Optional[str] = None


class CitationRecord(BaseModel):
    id: str
    source_id: str
    claim: str
    quote: str
    confidence: Literal["high", "medium", "low"] = "medium"
    verified: bool = False
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SourceScore(BaseModel):
    source_id: str
    relevance: float = Field(ge=0.0, le=1.0)
    quality: float = Field(ge=0.0, le=1.0)
    recency: float = Field(ge=0.0, le=1.0)
    content_length: float = Field(ge=0.0, le=1.0)
    total: float = Field(ge=0.0, le=1.0)


class ResearchSubQuestion(BaseModel):
    sub_question: str
    required_evidence_type: str


class ResearchPlan(BaseModel):
    main_query: str
    sub_questions: List[ResearchSubQuestion]
    target_domains: List[str] = Field(default_factory=list)


class AnswerEvaluation(BaseModel):
    verdict: Literal["pass", "revise"]
    missing_evidence: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    citation_precision: float = 0.0
    supported_citation_count: int = 0
    total_citation_count: int = 0
