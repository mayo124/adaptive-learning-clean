from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
import os
import logging
from groq import Groq

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Adaptive Learning Environment API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Groq client
groq_client = None
try:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment")
    groq_client = Groq(api_key=api_key)
    logger.info("Groq client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {e}")
    groq_client = None

class TonePersonalizationRequest(BaseModel):
    topic: str
    tone: str
    user_context: str = ""

class ContentGenerationRequest(BaseModel):
    topic: str
    user_answer: str
    tone: str = "formal"

class WordExplanationRequest(BaseModel):
    word: str
    context: str = ""

class AnalogyRequest(BaseModel):
    text: str

class APIResponse(BaseModel):
    success: bool
    data: Dict[str, Any] = None
    error: str = None

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

def detect_subject(topic: str) -> str:
    """Detect subject based on topic keywords"""
    topic_lower = topic.lower()
    
    # Physics keywords
    physics_keywords = ['force', 'motion', 'energy', 'wave', 'light', 'electricity', 'magnetism', 'gravity', 'acceleration', 'velocity', 'momentum', 'friction', 'projectile', 'thermodynamics', 'quantum', 'relativity', 'mechanics', 'optics', 'electromagnetism']
    
    # Chemistry keywords
    chemistry_keywords = ['chemical', 'reaction', 'bond', 'molecule', 'atom', 'compound', 'element', 'solution', 'acid', 'base', 'oxidation', 'reduction', 'catalyst', 'organic', 'inorganic', 'periodic', 'stoichiometry', 'equilibrium', 'ionic', 'covalent']
    
    # Biology keywords
    biology_keywords = ['cell', 'dna', 'protein', 'evolution', 'organism', 'genetics', 'ecosystem', 'photosynthesis', 'respiration', 'metabolism', 'enzyme', 'chromosome', 'mitosis', 'meiosis', 'taxonomy', 'anatomy', 'physiology', 'ecology', 'biodiversity']
    
    physics_score = sum(1 for keyword in physics_keywords if keyword in topic_lower)
    chemistry_score = sum(1 for keyword in chemistry_keywords if keyword in topic_lower)
    biology_score = sum(1 for keyword in biology_keywords if keyword in topic_lower)
    
    if physics_score > chemistry_score and physics_score > biology_score:
        return 'Physics'
    elif chemistry_score > biology_score:
        return 'Chemistry'
    elif biology_score > 0:
        return 'Biology'
    else:
        return 'General Science'

@app.post("/api/personalize-tone", response_model=APIResponse)
async def personalize_tone(request: TonePersonalizationRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        # Detect subject automatically
        subject = detect_subject(request.topic)
        
        # Create personalized content based on tone and context
        prompt = f"""
        Create concise, dynamic educational content about "{request.topic}" in {subject} with a {request.tone} tone.
        User context: {request.user_context}
        
        Format your response with:
        1. **Bold headings** for main sections
        2. Keep it under 400 words
        3. Include 2-3 key points with practical examples
        4. Make it engaging and dynamic
        5. Use bullet points for clarity
        
        Structure:
        **{request.topic}**
        
        **Key Concepts:**
        • [Point 1]
        • [Point 2]
        • [Point 3]
        
        **Real-World Applications:**
        • [Example 1]
        • [Example 2]
        
        **Why This Matters:**
        [Brief explanation]
        """
        
        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an expert educator who creates dynamic, engaging content with bold headings and concise explanations."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.7
        )
        
        content = response.choices[0].message.content
        
        return APIResponse(
            success=True,
            data={
                "topic": request.topic,
                "tone": request.tone,
                "content": content,
                "user_context": request.user_context,
                "subject": subject
            }
        )
        
    except Exception as e:
        logger.error(f"Error in personalize_tone: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

@app.post("/api/generate-content", response_model=APIResponse)
async def generate_content(request: ContentGenerationRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        # Generate educational content based on topic and user input
        prompt = f"""
        Topic: {request.topic}
        User request: {request.user_answer}
        Tone: {request.tone}
        
        Generate educational content that addresses the user's request about the topic.
        Make it informative, engaging, and appropriate for the specified tone.
        If the user is asking for a quiz or question, provide that. Otherwise, provide explanatory content.
        """
        
        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an expert educator who creates engaging educational content."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1000,
            temperature=0.7
        )
        
        content = response.choices[0].message.content
        
        return APIResponse(
            success=True,
            data={
                "topic": request.topic,
                "user_answer": request.user_answer,
                "generated_content": content,
                "tone": request.tone
            }
        )
        
    except Exception as e:
        logger.error(f"Error in generate_content: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

# Generate an analogy based on selected text
@app.post("/api/generate-analogy", response_model=APIResponse)
async def generate_analogy(request: AnalogyRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")

        prompt = f"Generate a clear, relatable analogy for the following text: {request.text}\nMake it easy to understand with a simple comparison."

        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You create simple, relatable analogies for complex topics."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.7
        )

        analogy = response.choices[0].message.content

        return APIResponse(
            success=True,
            data={"analogy": analogy}
        )

    except Exception as e:
        logger.error(f"Error in generate_analogy: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

# Chatbot endpoint
class ChatRequest(BaseModel):
    message: str
    context: str = ""

@app.post("/api/chat", response_model=APIResponse)
async def chat(request: ChatRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")

        prompt = f"""
        User message: {request.message}
        Context: {request.context}
        
        Respond as a helpful AI tutor who specializes in Physics, Chemistry, and Biology.
        Keep your response concise, educational, and engaging.
        """

        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an AI tutor specializing in science education. Be helpful, concise, and educational."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=300,
            temperature=0.7
        )

        chat_response = response.choices[0].message.content

        return APIResponse(
            success=True,
            data={"response": chat_response}
        )

    except Exception as e:
        logger.error(f"Error in chat: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

@app.post("/api/explain-word", response_model=APIResponse)
async def explain_word(request: WordExplanationRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        # Explain a word in context
        prompt = f"""
        Explain the word "{request.word}" in an educational context.
        Context: {request.context}
        
        Provide a clear, concise explanation that includes:
        1. Definition
        2. Usage in the given context (if provided)
        3. Related concepts or examples
        4. Why this word is important to understand
        """
        
        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an expert educator who explains concepts clearly and concisely."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.5
        )
        
        explanation = response.choices[0].message.content
        
        return APIResponse(
            success=True,
            data={
                "word": request.word,
                "context": request.context,
                "explanation": explanation
            }
        )
        
    except Exception as e:
        logger.error(f"Error in explain_word: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

class MCQRequest(BaseModel):
    topic: str
    content: str
    num_questions: int = 5
    complexity: str = "medium"

@app.post("/api/generate-mcq", response_model=APIResponse)
async def generate_mcq(request: MCQRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        prompt = f"""
        Based on the following content about "{request.topic}", generate {request.num_questions} multiple choice questions.
        Complexity level: {request.complexity}
        
        Content: {request.content[:1000]}...
        
        Format your response as a JSON object with this structure:
        {{
            "questions": [
                {{
                    "question": "Question text here?",
                    "options": ["Option A", "Option B", "Option C", "Option D"],
                    "correct_answer": 0,
                    "explanation": "Brief explanation of why this is correct"
                }}
            ]
        }}
        
        Make sure:
        1. Questions test understanding, not just memorization
        2. All options are plausible
        3. Explanations are clear and educational
        4. Questions match the {request.complexity} complexity level
        """
        
        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an expert educator who creates high-quality multiple choice questions. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=0.7
        )
        
        content = response.choices[0].message.content
        
        # Try to parse JSON from the response
        import json
        try:
            # Extract JSON from the response if it's wrapped in markdown
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                json_content = content[json_start:json_end].strip()
            else:
                json_content = content.strip()
            
            mcq_data = json.loads(json_content)
        except json.JSONDecodeError:
            # Fallback: create a simple question if JSON parsing fails
            mcq_data = {
                "questions": [
                    {
                        "question": f"What is a key concept related to {request.topic}?",
                        "options": [
                            "It's a fundamental principle",
                            "It's not important",
                            "It's only theoretical",
                            "It has no applications"
                        ],
                        "correct_answer": 0,
                        "explanation": f"Understanding {request.topic} is important for grasping fundamental concepts in this field."
                    }
                ]
            }
        
        return APIResponse(
            success=True,
            data=mcq_data
        )
        
    except Exception as e:
        logger.error(f"Error in generate_mcq: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

class RecommendationRequest(BaseModel):
    topic: str
    subject: str

@app.post("/api/recommendations", response_model=APIResponse)
async def get_recommendations(request: RecommendationRequest):
    try:
        if not groq_client:
            raise HTTPException(status_code=500, detail="Groq client not initialized")
        
        prompt = f"""
        Based on the topic "{request.topic}" in {request.subject}, suggest 5 related topics that a student should explore next.
        
        Format your response as a JSON object:
        {{
            "recommendations": [
                {{
                    "title": "Related Topic Name",
                    "description": "Brief description of why this is relevant",
                    "relevance_score": 0.95
                }}
            ]
        }}
        
        Make sure:
        1. Topics are logically connected to {request.topic}
        2. Descriptions explain the connection
        3. Relevance scores are between 0.7 and 1.0
        4. Topics progress from basic to more advanced concepts
        """
        
        response = groq_client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are an expert educator who suggests relevant learning paths. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=800,
            temperature=0.7
        )
        
        content = response.choices[0].message.content
        
        # Try to parse JSON from the response
        import json
        try:
            # Extract JSON from the response if it's wrapped in markdown
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                json_content = content[json_start:json_end].strip()
            else:
                json_content = content.strip()
            
            recommendations_data = json.loads(json_content)
        except json.JSONDecodeError:
            # Fallback recommendations
            recommendations_data = {
                "recommendations": [
                    {
                        "title": f"Advanced {request.topic}",
                        "description": f"Dive deeper into {request.topic} concepts",
                        "relevance_score": 0.9
                    },
                    {
                        "title": f"{request.topic} Applications",
                        "description": f"Real-world applications of {request.topic}",
                        "relevance_score": 0.85
                    },
                    {
                        "title": f"Related {request.subject} Concepts",
                        "description": f"Other important topics in {request.subject}",
                        "relevance_score": 0.8
                    }
                ]
            }
        
        return APIResponse(
            success=True,
            data=recommendations_data
        )
        
    except Exception as e:
        logger.error(f"Error in get_recommendations: {e}")
        return APIResponse(
            success=False,
            error=str(e)
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
