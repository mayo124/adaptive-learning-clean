"""
Vector database setup using FAISS for the AI Adaptive Learning Pipeline
"""

import os
import json
import logging
from pathlib import Path
import numpy as np
import faiss
from typing import List, Tuple


class VectorDatabase:
    def __init__(self, index_path: str, dimension: int, nlist: int = 100):
        logging.basicConfig(level=logging.INFO)
        self.index_path = Path(index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.nlist = nlist

        self.quantizer = faiss.IndexFlatL2(dimension)
        self.index = faiss.IndexIVFFlat(self.quantizer, dimension, nlist, faiss.METRIC_L2)

    def add_embeddings(self, embeddings: List[np.ndarray], ids: List[int]):
        logging.info("Adding embeddings to the FAISS index")
        np_embeddings = np.array(embeddings).astype('float32')
        self.index.train(np_embeddings)
        self.index.add_with_ids(np_embeddings, np.array(ids).astype('int64'))

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        logging.info("Performing a similarity search with the FAISS index")
        query_embedding = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_embedding, k=top_k)
        return list(zip(indices[0], distances[0]))

    def save_index(self):
        faiss.write_index(self.index, str(self.index_path))
        logging.info(f"FAISS index saved to {self.index_path}")

    def load_index(self):
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            logging.info(f"FAISS index loaded from {self.index_path}")
        else:
            logging.error(f"No index found at {self.index_path}")

    def is_trained(self) -> bool:
        return self.index.is_trained


if __name__ == "__main__":
    vector_db = VectorDatabase(
        index_path='data/embeddings/faiss_index',
        dimension=384,
        nlist=100
    )

    # Example of how to add embeddings to the index
    # Assertions are just to make sure everything is set before running
    embeddings_example = [np.random.rand(384).astype('float32') for _ in range(1000)]
    ids_example = list(range(1000))
    
    vector_db.add_embeddings(embeddings_example, ids_example)
    vector_db.save_index()
