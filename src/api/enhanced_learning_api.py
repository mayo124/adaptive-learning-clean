#!/usr/bin/env python3
"""
Enhanced Learning API with Multi-Vector Similarity
API endpoint for the educational content generator
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import sys
from pathlib import Path
import logging
from fastapi.middleware.cors import CORSMiddleware

# Add the parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.educational_content_generator import EducationalContentGenerator

# Initialize logging
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Enhanced Learning API", version="1.0.0")

# Add CORS middleware to allow frontend on any port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global generator instance
generator = None

class LearningRequest(BaseModel):
    topic: str
    user_answer: str
    previous_summary: Optional[str] = None

class LearningResponse(BaseModel):
    topic: str
    user_answer: str
    generated_content: str
    retrieved_chunks: int
    chunk_subjects: list
    similarity_scores: list

@app.on_event("startup")
async def startup_event():
    """Initialize the educational content generator on startup"""
    global generator
    try:
        generator = EducationalContentGenerator()
        logging.info("Educational Content Generator initialized successfully")
    except Exception as e:
        logging.error(f"Failed to initialize generator: {e}")
        raise

@app.post("/generate-content", response_model=LearningResponse)
async def generate_content(request: LearningRequest):
    """
    Generate enhanced educational content with follow-up recommendations
    using multi-vector similarity
    """
    try:
        if generator is None:
            raise HTTPException(status_code=500, detail="Generator not initialized")
        
        result = generator.generate_enhanced_content(
            topic=request.topic,
            user_answer=request.user_answer,
            previous_summary=request.previous_summary or ""
        )
        
        return LearningResponse(**result)
    
    except Exception as e:
        logging.error(f"Error generating content: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating content: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "generator_initialized": generator is not None,
        "message": "Enhanced Learning API is running"
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Enhanced Learning API with Multi-Vector Similarity",
        "version": "1.0.0",
        "features": [
            "Multi-vector similarity search",
            "Topic + user answer embedding blend",
            "Personalized follow-up recommendations",
            "Cross-subject content retrieval"
        ],
        "endpoints": {
            "POST /generate-content": "Generate enhanced learning content",
            "GET /health": "Health check",
            "GET /": "API information"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
