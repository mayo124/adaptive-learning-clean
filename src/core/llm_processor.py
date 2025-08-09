"""
LLM Processing module for AI Adaptive Learning Pipeline
Generates summaries and follow-up topics using GROQ API
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional
from groq import Groq
from datetime import datetime
import re

# Add the parent directory to sys.path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(level=logging.INFO)


class LLMProcessor:
    def __init__(self, api_key: str, model_name: str = "llama3-8b-8192"):
        self.client = Groq(api_key=api_key)
        self.model_name = model_name

    def generate_summary(self, topic: str, content: str) -> str:
        """Generate a 300-word summary of the given content"""
        prompt = f"""
        Based on the following content about {topic}, provide a comprehensive 300-word summary that explains the concept clearly and concisely.

        Content:
        {content}

        STRUCTURE YOUR SUMMARY WITH:
        - Use subheadings or bolded structure (even in plain text) to break flow
        - Number key steps/processes (1. Initiation:... 2. Elongation:...)
        - Clarify technical terms and enzyme names properly
        - Drop stats unless you explain why they matter
        - End with a one-liner that reinforces the purpose/importance
        
        Example structure:
        **Overview:** Brief introduction
        **Key Process:**
        1. Step 1: Description...
        2. Step 2: Description...
        **Significance:** Why this matters with a reinforcing one-liner.
        
        Provide exactly 300 words that are educational, well-structured, and clear.
        """

        try:
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"Error generating summary: {e}")
            return f"Error generating summary for {topic}"

    def suggest_followup_topics(self, topic: str, summary: str, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Suggest follow-up science topics for further learning"""
        # Format the prompt for related topics
        prompt = f"""
You are a learning assistant.

Given:
- The original topic: {topic}
- The 300-word summary: {summary}
- Retrieved content chunks: [chunk count: {len(retrieved_chunks)}]

Generate 3 smart, closely related follow-up science topics.
Each topic should:
- Build naturally on the user's current understanding
- Be short enough to explain in 300 words
- Include a 1-line explanation of why it's the next step

Do not repeat what's already been covered.

### OUTPUT (Return ONLY JSON):
```json
[
  {{"topic": "Follow-up topic 1", "explanation": "Why this is the next step"}},
  {{"topic": "Follow-up topic 2", "explanation": "Why this is the next step"}},
  {{"topic": "Follow-up topic 3", "explanation": "Why this is the next step"}}
]
```
"""

        try:
            logging.info(f"Suggesting follow-up topics for: {topic}")

            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                max_tokens=500,
                temperature=0.7
            )
            content = response.choices[0].message.content.strip()

            # Extract JSON array from response
            try:
                json_match = re.search(r'\[.*?\]', content, re.DOTALL)
                if json_match:
                    topics = json.loads(json_match.group())
                    return topics if isinstance(topics, list) else []
            except Exception as e:
                logging.error(f"Error parsing JSON: {e}")
                return []

        except Exception as e:
            logging.error(f"Error suggesting follow-up topics: {e}")
            return []

    def process_learning_content(self, topic: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Process retrieved chunks to generate complete learning content"""

        # Combine content from retrieved chunks
        combined_content = "\n\n".join([chunk.get('content', '') for chunk in retrieved_chunks])

        # Limit content length to avoid token limits
        if len(combined_content) > 4000:
            combined_content = combined_content[:4000] + "..."

        logging.info(f"Processing learning content for topic: {topic}")

        # Generate all components
        summary = self.generate_summary(topic, combined_content)
        followup_topics = self.suggest_followup_topics(topic, summary, retrieved_chunks)

        return {
            "topic": topic,
            "summary": summary,
            "followup_topics": followup_topics,
            "retrieved_chunks": len(retrieved_chunks),
            "processing_time": datetime.now().isoformat()
        }


if __name__ == "__main__":
    # Test the LLM processor
    processor = LLMProcessor(api_key=os.getenv('GROQ_API_KEY'))

    test_content = """
    Newton's second law of motion states that the acceleration of an object is directly proportional to the net force acting on it and inversely proportional to its mass. This can be expressed mathematically as F = ma, where F is the net force, m is the mass, and a is the acceleration.
    """

    result = processor.process_learning_content("Newton's Second Law", [{"content": test_content}])
    print(json.dumps(result, indent=2))
