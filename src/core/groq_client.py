"""
GROQ API integration for AI Adaptive Learning Pipeline
"""

import os
import logging
from typing import Dict, Any
import httpx

# Add the parent directory to sys.path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(level=logging.INFO)


class GroqAPIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.groq.com/v1"
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }

    async def perform_llm_function(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        logging.info(f"Calling GROQ API endpoint: {endpoint}")
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{self.base_url}/{endpoint}", headers=self.headers, json=payload)
            response.raise_for_status()
            return response.json()


if __name__ == "__main__":
    api_client = GroqAPIClient(api_key=os.getenv('GROQ_API_KEY'))

    payload = {
        "query": "Explain Newton's Second Law",
        "chunks": [{"id": "8647b160-0c87-4b81-9fa2-e4ba421e6fcb", "content": "Newton's second law of motion..."}],
        "options": {
            "summary": True,
            "learning_pathway": True,
            "mcq": True
        }
    }  

    response = api_client.perform_llm_function(endpoint="generate-learning-content", payload=payload)
    print(response)
