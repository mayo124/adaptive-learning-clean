"""
Embedding generation module for the AI Adaptive Learning Pipeline
"""

import os
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from datetime import datetime
from time import time
import numpy as np

# Add the parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Define models locally to avoid import issues
from typing import Optional

class ContentChunk(BaseModel):
    id: str
    content: str
    subject: str
    chapter: Optional[str] = None
    topic: Optional[str] = None
    subtopic: Optional[str] = None
    page_number: Optional[int] = None
    word_count: int
    chunk_index: int
    metadata: Dict[str, Any] = {}
    created_at: str

class EmbeddingRecord(BaseModel):
    chunk_id: str
    embedding: List[float]
    dimension: int
    model_name: str
    created_at: str = datetime.now().isoformat()


class EmbeddingGenerator:
    def __init__(self, model_name: str, embedding_path: str):
        logging.basicConfig(level=logging.INFO)
        self.model = SentenceTransformer(model_name)
        self.embedding_path = Path(embedding_path)
        self.embedding_path.mkdir(parents=True, exist_ok=True)

    def generate_embeddings(self, content_chunks: List[ContentChunk]) -> List[EmbeddingRecord]:
        logging.info(f"Generating embeddings for {len(content_chunks)} chunks")
        
        # Extract content text from chunks
        texts = [chunk.content for chunk in content_chunks]
        
        # Generate embeddings in batches
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True)
        
        # Create embedding records
        embedding_records = []
        for chunk, emb in zip(content_chunks, embeddings):
            record = EmbeddingRecord(
                chunk_id=chunk.id,
                embedding=emb.tolist(),
                dimension=len(emb),
                model_name=self.model._modules['0'].__class__.__name__ if hasattr(self.model, '_modules') else 'SentenceTransformer',
                created_at=datetime.now().isoformat()
            )
            embedding_records.append(record)
        
        return embedding_records

    def save_embeddings(self, embeddings: List[EmbeddingRecord], filename: str):
        output_file = self.embedding_path / f"{filename}_embeddings.jsonl"
        with open(output_file, 'w', encoding='utf-8') as file:
            for record in embeddings:
                record_dict = {
                    "chunk_id": record.chunk_id,
                    "embedding": record.embedding,
                    "dimension": record.dimension,
                    "model_name": record.model_name,
                    "created_at": record.created_at
                }
                file.write(f"{json.dumps(record_dict)}\n")
        logging.info(f"Embeddings saved to {output_file}")

    def process_and_save_embeddings(self, input_file: str, output_file: str):
        logging.info(f"Processing embeddings from {input_file}")
        
        # Load content chunks from JSON lines file
        content_chunks = []
        with open(input_file, 'r', encoding='utf-8') as file:
            for line in file:
                chunk_data = json.loads(line.strip())
                chunk = ContentChunk(**chunk_data)
                content_chunks.append(chunk)
        
        logging.info(f"Loaded {len(content_chunks)} chunks from {input_file}")
        
        # Generate embeddings
        embeddings = self.generate_embeddings(content_chunks)
        
        # Save embeddings
        self.save_embeddings(embeddings, output_file)


if __name__ == "__main__":
    embedding_generator = EmbeddingGenerator(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        embedding_path='data/embeddings'
    )

    raw_files = [
        'data/processed/Biology2e-WEB_chunks.jsonl',
        'data/processed/Chemistry2e-WEB_chunks.jsonl',
        'data/processed/College_Physics_2e-WEB_chunks.jsonl'
    ]

    for file_path in raw_files:
        file_name = Path(file_path).stem
        embedding_generator.process_and_save_embeddings(file_path, file_name)
