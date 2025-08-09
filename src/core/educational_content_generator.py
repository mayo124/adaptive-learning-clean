#!/usr/bin/env python3
"""
Educational Content Generator with Multi-Vector Similarity
Recommends follow-up learning topics using topic + user answer embeddings
"""

import json
import logging
import sys
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import faiss

# Add the parent directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
load_dotenv()

from src.core.faiss_db import VectorDatabase
from groq import Groq

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class EducationalContentGenerator:
    """
    Enhanced educational content generator using multi-vector similarity
    for personalized follow-up topic recommendations
    """
    
    def __init__(self, 
                 embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 index_path: str = 'data/embeddings/faiss_index',
                 id_mapping_path: str = 'data/embeddings/id_mapping.json',
                 groq_api_key: str = None):
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize FAISS vector database
        self.vector_db = VectorDatabase(index_path=index_path, dimension=384)
        self.vector_db.load_index()
        
        # Load ID mapping
        with open(id_mapping_path, 'r') as f:
            self.id_mapping = json.load(f)
        
        # Initialize LLM client
        self.groq_client = Groq(api_key=groq_api_key or os.getenv('GROQ_API_KEY'))
        
        # Load processed chunks for content retrieval
        self.chunk_files = [
            'data/processed/Biology2e-WEB_chunks.jsonl',
            'data/processed/Chemistry2e-WEB_chunks.jsonl',
            'data/processed/College_Physics_2e-WEB_chunks.jsonl',
            'data/processed/ChemistryAtomsFirst2e-WEB_chunks.jsonl',
            'data/processed/ConceptsofBiology-WEB_chunks.jsonl',
            'data/processed/OrganicChemistry-WEB_lNotFqg_chunks.jsonl',
            'data/processed/UniversityPhysicsVol1-WEB_chunks.jsonl',
            'data/processed/UniversityPhysicsVolume2-WEB_5eNhMSa_chunks.jsonl',
            'data/processed/UniversityPhysicsVolume3-WEB_chunks.jsonl'
        ]
        
        logging.info("Educational Content Generator initialized successfully")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for given text"""
        return self.embedding_model.encode([text])[0]
    
    def blend_scores(self, topic_hits: List[Tuple[int, float]], 
                    answer_hits: List[Tuple[int, float]], 
                    topic_weight: float = 0.7, 
                    answer_weight: float = 0.3) -> List[Tuple[int, float]]:
        """
        Blend similarity scores from topic and answer embeddings
        """
        # Convert to dictionaries for easier manipulation
        topic_scores = {idx: score for idx, score in topic_hits}
        answer_scores = {idx: score for idx, score in answer_hits}
        
        # Get all unique indices
        all_indices = set(topic_scores.keys()) | set(answer_scores.keys())
        
        # Calculate blended scores
        blended_scores = []
        for idx in all_indices:
            # Get scores (use high value if not found, since lower distance = higher similarity)
            topic_score = topic_scores.get(idx, 2.0)  # High distance = low similarity
            answer_score = answer_scores.get(idx, 2.0)
            
            # Weighted average (lower is better for distances)
            blended_score = topic_weight * topic_score + answer_weight * answer_score
            blended_scores.append((idx, blended_score))
        
        # Sort by blended score (ascending for distances)
        blended_scores.sort(key=lambda x: x[1])
        
        return blended_scores
    
    def fetch_chunks(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch actual content chunks by their IDs"""
        chunks = []
        
        for chunk_id in chunk_ids:
            # Search through all chunk files
            for file_path in self.chunk_files:
                try:
                    if Path(file_path).exists():
                        with open(file_path, 'r', encoding='utf-8') as f:
                            for line in f:
                                chunk = json.loads(line.strip())
                                if chunk.get('id') == chunk_id:
                                    chunks.append(chunk)
                                    break
                except Exception as e:
                    logging.error(f"Error reading {file_path}: {e}")
                    continue
        
        return chunks
    
    def generate_in_tone(self, sentence: str, tone: str) -> str:
        """
        Generate content that blends 50% academic tone with 50% personalized tone.
        This ensures educational value while adapting to user preferences.

        Args:
            sentence (str): The original sentence.
            tone (str): The desired personalization tone (e.g., 'Casual', 'Formal').

        Returns:
            str: Content blended with academic foundation and personalized style.
        """
        # Base academic foundation that all content should maintain
        academic_foundation = """
        Maintain scientific accuracy, use proper terminology, and include key concepts.
        Ensure educational value and factual correctness throughout.
        """
        
        # Personalized tone additions (50% of the style)
        tone_personalizations = {
            'Casual': """
            Present information in a conversational, friendly manner.
            Use relatable examples and everyday language while keeping scientific accuracy.
            Make it feel approachable and easy to understand.
            """,
            
            'Formal': """
            Use professional, structured language with proper academic conventions.
            Maintain formal tone while being accessible and clear.
            Present information in a organized, authoritative manner.
            """,
            
            'Academic': """
            Use scholarly language with technical terminology and theoretical depth.
            Include mathematical relationships and detailed explanations.
            Maintain rigorous academic standards throughout.
            """,
            
            'Dramatic': """
            Use vivid imagery and engaging storytelling while maintaining scientific accuracy.
            Create emotional connection to the concepts without sacrificing educational content.
            Make science feel exciting and captivating.
            """,
            
            'Journalistic': """
            Present information in clear, factual manner suitable for general audience.
            Use news-style structure with who, what, when, where, why approach.
            Balance accessibility with scientific precision.
            """,
            
            'Reflective': """
            Include thoughtful observations and philosophical connections to the concepts.
            Encourage deeper thinking while maintaining scientific foundation.
            Connect concepts to broader understanding and personal relevance.
            """
        }

        personalization = tone_personalizations.get(tone, tone_personalizations['Formal'])
        
        full_prompt = f"""
        Rewrite the following content using a balanced approach:
        
        50% Academic Foundation: {academic_foundation}
        50% Personalized Style: {personalization}
        
        Original content: {sentence}
        
        Create content that maintains educational rigor while adapting to the specified style.
        The result should be both scientifically accurate and engaging in the chosen tone.
        """

        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": full_prompt}],
                model="llama3-8b-8192",
                max_tokens=200,
                temperature=0.6
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            logging.error(f"Error generating blended tone: {e}")
            return "Error generating the content"

    def multi_vector_retrieve(self, topic: str, user_answer: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using multi-vector similarity (topic + user answer)
        """
        logging.info(f"Performing multi-vector retrieval for topic: {topic}")
        
        # Generate embeddings
        topic_vec = self.embed_text(topic)
        answer_vec = self.embed_text(user_answer)
        
        # Perform similarity search for both vectors
        topic_hits = self.vector_db.search(topic_vec, top_k=10)
        answer_hits = self.vector_db.search(answer_vec, top_k=10)
        
        # Blend scores
        final_hits = self.blend_scores(topic_hits, answer_hits)
        
        # Get top k results
        top_results = final_hits[:k]
        
        # Convert FAISS indices to chunk IDs
        chunk_ids = []
        for idx, score in top_results:
            chunk_id = self.id_mapping.get(str(idx))
            if chunk_id:
                chunk_ids.append(chunk_id)
        
        # Fetch actual chunks
        retrieved_chunks = self.fetch_chunks(chunk_ids)
        
        # Add similarity scores to chunks
        for i, chunk in enumerate(retrieved_chunks):
            if i < len(top_results):
                chunk['similarity_score'] = top_results[i][1]
        
        logging.info(f"Retrieved {len(retrieved_chunks)} chunks using multi-vector similarity")
        return retrieved_chunks
    
    def generate_tone_personalized_content(self, topic: str, tone: str = "casual", 
                                          user_context: str = None) -> Dict[str, Any]:
        """
        Generate personalized educational content with specific tone
        """
        # Create base educational content
        base_prompt = f"""
        Create educational content about {topic} for a high school student.
        
        {f"Additional context: {user_context}" if user_context else ""}
        
        Focus on:
        1. Clear explanation of core concepts
        2. Practical examples and applications
        3. Why this topic matters
        4. Key takeaways
        
        Write approximately 300-350 words.
        """
        
        try:
            # Generate base content
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": base_prompt}],
                model="llama3-8b-8192",
                max_tokens=600,
                temperature=0.7
            )
            
            base_content = response.choices[0].message.content.strip()
            
            # Apply tone personalization
            personalized_content = self.generate_in_tone(base_content, tone)
            
            return {
                "content": personalized_content,
                "word_count": len(personalized_content.split())
            }
            
        except Exception as e:
            logging.error(f"Error generating tone-personalized content: {e}")
            return {
                "content": f"Error generating content for {topic}",
                "word_count": 0
            }
    
    def explain_word(self, word: str, context: str = "general", tone: str = "casual") -> Dict[str, Any]:
        """
        Explain a specific word with context and tone personalization
        """
        prompt = f"""
        Explain the word "{word}" in the context of {context}.
        
        Include:
        1. Definition in simple terms
        2. How it's used in {context}
        3. A practical example
        4. Why it's important to understand
        
        Keep the explanation concise but informative (about 100-150 words).
        """
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama3-8b-8192",
                max_tokens=300,
                temperature=0.6
            )
            
            base_explanation = response.choices[0].message.content.strip()
            
            # Apply tone personalization
            personalized_explanation = self.generate_in_tone(base_explanation, tone)
            
            return {
                "explanation": personalized_explanation
            }
            
        except Exception as e:
            logging.error(f"Error explaining word: {e}")
            return {
                "explanation": f"Error explaining the word '{word}'"
            }
    
    def generate_enhanced_content(self, topic: str, user_answer: str, 
                                tone: str = "casual", previous_summary: str = None) -> Dict[str, Any]:
        """
        Generate enhanced educational content with follow-up recommendations
        """
        # Retrieve relevant chunks using multi-vector similarity
        retrieved_chunks = self.multi_vector_retrieve(topic, user_answer, k=5)
        
        # Prepare content for LLM
        chunk_contents = []
        for chunk in retrieved_chunks:
            content = chunk.get('content', '')
            subject = chunk.get('subject', 'unknown')
            chunk_contents.append(f"[{subject.upper()}] {content}")
        
        combined_content = "\n\n".join(chunk_contents)
        
        # Limit content length
        if len(combined_content) > 3000:
            combined_content = combined_content[:3000] + "..."
        
        # Generate enhanced content using LLM
        prompt = f"""
You are an educational content generator using multi-vector similarity to recommend follow-up learning topics.

Input:
- Topic: {topic}
- User's explanation/answer: {user_answer}
- Retrieved content chunks (semantically diverse but topically relevant):
{combined_content}

Your task is to:
1. Write a crisp, high-school-level summary (max 320 words) of the current topic.
2. Recommend 3 follow-up topics that extend, deepen, or connect this knowledge logically.
3. For each follow-up, provide a one-line rationale — why it's the next best step.
4. DO NOT repeat the current topic with superficial wording.
5. DO NOT assume a fixed syllabus or tree. Think lateral growth, depth, or bridge topics.
6. Keep the summary readable, not textbook-dense.

Output Format:

📄 TOPIC: {topic}

📝 SUMMARY:
[Your crisp, engaging summary here - max 320 words]

🧠 FOLLOW-UP TOPICS:
1. [Topic Name] — [One-line rationale]
2. [Topic Name] — [One-line rationale]
3. [Topic Name] — [One-line rationale]
        """
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama3-8b-8192",
                max_tokens=800,
                temperature=0.7
            )
            
            content = response.choices[0].message.content.strip()
            
            return {
                "topic": topic,
                "user_answer": user_answer,
                "generated_content": content,
                "retrieved_chunks": len(retrieved_chunks),
                "chunk_subjects": [chunk.get('subject', 'unknown') for chunk in retrieved_chunks],
                "similarity_scores": [chunk.get('similarity_score', 0) for chunk in retrieved_chunks]
            }
            
        except Exception as e:
            logging.error(f"Error generating content: {e}")
            return {
                "topic": topic,
                "user_answer": user_answer,
                "generated_content": f"Error generating content for {topic}",
                "retrieved_chunks": len(retrieved_chunks),
                "error": str(e)
            }


def main():
    """Demo the enhanced educational content generator"""
    print("🎓 ENHANCED EDUCATIONAL CONTENT GENERATOR")
    print("🔍 Using Multi-Vector Similarity for Follow-up Recommendations")
    print("=" * 80)
    
    # Initialize the generator
    generator = EducationalContentGenerator()
    
    # Test cases with different topics and user answers
    test_cases = [
        {
            "topic": "Photosynthesis in Plants",
            "user_answer": "Photosynthesis is when plants use sunlight to make food. The chloroplasts capture light energy and convert CO2 and water into glucose and oxygen. This happens in two stages - light reactions and Calvin cycle."
        },
        {
            "topic": "Chemical Bonding",
            "user_answer": "Chemical bonds form when atoms share or transfer electrons. Ionic bonds happen when electrons are transferred, while covalent bonds happen when electrons are shared between atoms."
        },
        {
            "topic": "Newton's Laws of Motion",
            "user_answer": "Newton's first law says objects at rest stay at rest unless acted upon by a force. The second law is F=ma, relating force, mass, and acceleration. The third law states that for every action, there's an equal and opposite reaction."
        },
        {
            "topic": "DNA Replication",
            "user_answer": "DNA replication is the process where DNA makes copies of itself. It happens during cell division so each new cell gets the same genetic information. Enzymes like DNA polymerase help build the new DNA strands."
        }
    ]
    
    # Generate content for each test case
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"🧪 TEST CASE {i}")
        print(f"{'='*80}")
        
        result = generator.generate_enhanced_content(
            topic=test_case["topic"],
            user_answer=test_case["user_answer"]
        )
        
        print(f"📊 RETRIEVAL STATS:")
        print(f"   Retrieved chunks: {result['retrieved_chunks']}")
        print(f"   Subjects covered: {set(result['chunk_subjects'])}")
        print(f"   Similarity scores: {[f'{score:.3f}' for score in result['similarity_scores'][:3]]}")
        
        print(f"\n{result['generated_content']}")
        
        # Add delay to avoid rate limiting
        import time
        time.sleep(3)
    
    print(f"\n{'='*80}")
    print("✅ DEMO COMPLETED!")
    print("🎯 Multi-vector similarity successfully implemented for personalized learning")
    print("🚀 System ready for adaptive learning integration")
    print("=" * 80)


if __name__ == "__main__":
    main()
