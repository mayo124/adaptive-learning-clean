"""
Data models and schemas for the AI Adaptive Learning Pipeline
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
import uuid


class ContentChunk(BaseModel):
    """Model for a processed content chunk"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    subject: str
    chapter: Optional[str] = None
    topic: Optional[str] = None
    subtopic: Optional[str] = None
    page_number: Optional[int] = None
    word_count: int
    chunk_index: int
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)


class EmbeddingRecord(BaseModel):
    """Model for embedding records"""
    chunk_id: str
    embedding: List[float]
    dimension: int
    model_name: str
    created_at: datetime = Field(default_factory=datetime.now)


class QueryRequest(BaseModel):
    """Model for query requests"""
    query: str
    subject: Optional[str] = None
    top_k: int = Field(default=5)
    similarity_threshold: float = Field(default=0.7)


class RetrievalResult(BaseModel):
    """Model for retrieval results"""
    chunk: ContentChunk
    similarity_score: float
    rank: int


class LearningPathway(BaseModel):
    """Model for learning pathways"""
    topic: str
    concepts: List[str]
    difficulty_level: str
    estimated_time: Optional[str] = None


class MCQOption(BaseModel):
    """Model for MCQ options"""
    label: str
    text: str


class MCQuestion(BaseModel):
    """Model for multiple choice questions"""
    question: str
    options: List[MCQOption]
    correct_answer: str
    explanation: str
    difficulty: str = "medium"


class LearningResponse(BaseModel):
    """Complete response model for the learning pipeline"""
    topic: str
    subject: str
    summary: str
    learning_pathway: LearningPathway
    mcq: MCQuestion
    retrieved_chunks: List[RetrievalResult]
    confidence_score: float
    processing_time: float


class DocumentMetadata(BaseModel):
    """Model for document metadata"""
    filename: str
    subject: str
    title: Optional[str] = None
    author: Optional[str] = None
    publication_date: Optional[str] = None
    total_pages: Optional[int] = None
    total_words: Optional[int] = None
    chapters: List[str] = Field(default_factory=list)


class ProcessingStatus(BaseModel):
    """Model for processing status"""
    document_id: str
    status: str  # "processing", "completed", "failed"
    progress: float  # 0.0 to 1.0
    message: str
    chunks_processed: int
    total_chunks: int
    started_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
