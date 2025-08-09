"""
Retriever system for the AI Adaptive Learning Pipeline
"""

import json
import logging
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any

# Add the parent directory to sys.path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vector_db.faiss_db import VectorDatabase


class Retriever:
    def __init__(self, embedding_model: str, index_path: str, id_mapping_path: str):
        logging.basicConfig(level=logging.INFO)
        self.model = SentenceTransformer(embedding_model)
        self.vector_db = VectorDatabase(index_path=index_path, dimension=384)
        self.vector_db.load_index()

        with open(id_mapping_path, 'r') as f:
            self.id_mapping = json.load(f)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Encode the query to get its embedding
        logging.info(f"Encoding query: {query}")
        query_embedding = self.model.encode([query], show_progress_bar=False)[0]

        # Perform similarity search
        logging.info("Performing similarity search")
        results = self.vector_db.search(query_embedding, top_k)

        # Convert integer IDs back to original UUIDs
        retrieved = [{
            'uuid': self.id_mapping[str(idx)],
            'distance': dist
        } for idx, dist in results]

        return retrieved


if __name__ == "__main__":
    retriever = Retriever(
        embedding_model='sentence-transformers/all-MiniLM-L6-v2',
        index_path='data/embeddings/faiss_index',
        id_mapping_path='data/embeddings/id_mapping.json'
    )

    query = "Explain Newton's Second Law"
    results = retriever.retrieve(query=query, top_k=5)
    for result in results:
        logging.info(f"UUID: {result['uuid']} - Distance: {result['distance']}")
