#!/usr/bin/env python3
"""
Enhanced Educational Content Generator with Pinecone Multi-Vector Similarity
Uses Pinecone cloud vector database instead of local FAISS
"""

import json
import logging
import sys
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from pinecone import Pinecone
from groq import Groq

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PineconeEducationalContentGenerator:
    """
    Enhanced educational content generator using Pinecone cloud vector database
    with multi-vector similarity for personalized follow-up topic recommendations
    """
    
    def __init__(self, 
                 embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 index_name: str = 'ai-adaptive-learning',
                 groq_api_key: str = None):
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize Pinecone
        self.pinecone_api_key = os.getenv('PINECONE_API_KEY')
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY not found in environment variables")
        
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index = self.pc.Index(index_name)
        
        # Initialize LLM client
        self.groq_client = Groq(api_key=groq_api_key or os.getenv('GROQ_API_KEY'))
        
        # Load processed chunks for content retrieval
        self.chunk_files = [
            '../../../data/processed/Biology2e-WEB_chunks.jsonl',
            '../../../data/processed/Chemistry2e-WEB_chunks.jsonl',
            '../../../data/processed/College_Physics_2e-WEB_chunks.jsonl',
            '../../../data/processed/ChemistryAtomsFirst2e-WEB_chunks.jsonl',
            '../../../data/processed/ConceptsofBiology-WEB_chunks.jsonl',
            '../../../data/processed/OrganicChemistry-WEB_lNotFqg_chunks.jsonl',
            '../../../data/processed/UniversityPhysicsVol1-WEB_chunks.jsonl',
            '../../../data/processed/UniversityPhysicsVolume2-WEB_5eNhMSa_chunks.jsonl',
            '../../../data/processed/UniversityPhysicsVolume3-WEB_chunks.jsonl'
        ]
        
        logging.info("Pinecone Educational Content Generator initialized successfully")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for given text"""
        return self.embedding_model.encode([text])[0]
    
    def fetch_chunks(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch actual content chunks by their IDs"""
        chunks = []
        
        for chunk_id in chunk_ids:
            # Search through all chunk files
            for file_path in self.chunk_files:
                try:
                    full_path = Path(__file__).parent / file_path
                    if full_path.exists():
                        with open(full_path, 'r', encoding='utf-8') as f:
                            for line in f:
                                chunk = json.loads(line.strip())
                                if chunk.get('id') == chunk_id:
                                    chunks.append(chunk)
                                    break
                except Exception as e:
                    logging.error(f"Error reading {file_path}: {e}")
                    continue
        
        return chunks
    
    def multi_vector_retrieve(self, topic: str, user_answer: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve chunks using multi-vector similarity (topic + user answer) with Pinecone
        """
        logging.info(f"Performing Pinecone multi-vector retrieval for topic: {topic}")
        
        # Generate embeddings
        topic_vec = self.embed_text(topic)
        answer_vec = self.embed_text(user_answer)
        
        # Blend embeddings (70% topic, 30% user answer)
        blended_embedding = (0.7 * topic_vec + 0.3 * answer_vec).tolist()
        
        try:
            # Query Pinecone
            results = self.index.query(
                vector=blended_embedding,
                top_k=k,
                include_metadata=True
            )
            
            # Format results
            retrieved_chunks = []
            chunk_ids = []
            
            for match in results['matches']:
                chunk_ids.append(match['id'])
            
            # Fetch actual chunks
            retrieved_chunks = self.fetch_chunks(chunk_ids)
            
            # Add similarity scores to chunks
            for i, chunk in enumerate(retrieved_chunks):
                if i < len(results['matches']):
                    chunk['similarity_score'] = results['matches'][i]['score']
                    chunk['metadata'] = results['matches'][i].get('metadata', {})
            
            logging.info(f"Retrieved {len(retrieved_chunks)} chunks using Pinecone multi-vector similarity")
            return retrieved_chunks
            
        except Exception as e:
            logging.error(f"Error in Pinecone multi-vector retrieval: {e}")
            return []
    
    def generate_enhanced_content(self, topic: str, user_answer: str, 
                                previous_summary: str = None) -> Dict[str, Any]:
        """
        Generate enhanced educational content with follow-up recommendations using Pinecone
        """
        # Retrieve relevant chunks using Pinecone multi-vector similarity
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
You are an educational content generator using Pinecone cloud vector database with multi-vector similarity to recommend follow-up learning topics.

Input:
- Topic: {topic}
- User's explanation/answer: {user_answer}
- Retrieved content chunks from Pinecone (semantically diverse but topically relevant):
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
                "similarity_scores": [chunk.get('similarity_score', 0) for chunk in retrieved_chunks],
                "vector_database": "Pinecone Cloud"
            }
            
        except Exception as e:
            logging.error(f"Error generating content: {e}")
            return {
                "topic": topic,
                "user_answer": user_answer,
                "generated_content": f"Error generating content for {topic}",
                "retrieved_chunks": len(retrieved_chunks),
                "error": str(e),
                "vector_database": "Pinecone Cloud"
            }
    
    def get_pinecone_stats(self):
        """Get Pinecone index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return stats
        except Exception as e:
            logging.error(f"Error getting Pinecone stats: {e}")
            return None

def main():
    """Demo the Pinecone educational content generator"""
    print("🎓 PINECONE EDUCATIONAL CONTENT GENERATOR")
    print("☁️ Using Pinecone Cloud Vector Database")
    print("=" * 80)
    
    # Initialize the generator
    try:
        generator = PineconeEducationalContentGenerator()
        
        # Get Pinecone stats
        stats = generator.get_pinecone_stats()
        if stats:
            print(f"📊 Pinecone Index Stats: {stats.get('total_vector_count', 'N/A')} vectors")
        
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Test cases with different topics and user answers
    test_cases = [
        {
            "topic": "Photosynthesis in Plants",
            "user_answer": "Photosynthesis is when plants use sunlight to make food. The chloroplasts capture light energy and convert CO2 and water into glucose and oxygen. This happens in two stages - light reactions and Calvin cycle."
        },
        {
            "topic": "CRISPR Gene Editing",
            "user_answer": "CRISPR is a gene editing technology that allows scientists to make precise changes to DNA. It uses guide RNAs to target specific DNA sequences and Cas proteins to cut the DNA."
        }
    ]
    
    # Generate content for each test case
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"🧪 PINECONE TEST CASE {i}")
        print(f"{'='*80}")
        
        result = generator.generate_enhanced_content(
            topic=test_case["topic"],
            user_answer=test_case["user_answer"]
        )
        
        print(f"📊 PINECONE RETRIEVAL STATS:")
        print(f"   Vector Database: {result.get('vector_database', 'Unknown')}")
        print(f"   Retrieved chunks: {result['retrieved_chunks']}")
        print(f"   Subjects covered: {set(result['chunk_subjects'])}")
        print(f"   Similarity scores: {[f'{score:.3f}' for score in result['similarity_scores'][:3]]}")
        
        print(f"\n{result['generated_content']}")
        
        # Add delay to avoid rate limiting
        import time
        time.sleep(3)
    
    print(f"\n{'='*80}")
    print("✅ PINECONE DEMO COMPLETED!")
    print("☁️ Multi-vector similarity successfully implemented with Pinecone")
    print("🚀 System ready for cloud-based adaptive learning integration")
    print("=" * 80)

if __name__ == "__main__":
    main()
