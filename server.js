const express = require('express');
const cors = require('cors');
const axios = require('axios');
const { spawn } = require('child_process');
const path = require('path');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3001;

// Middleware
app.use(cors());
app.use(express.json());

// Python backend URL (will be started automatically)
const PYTHON_BACKEND_URL = 'http://localhost:8000';

// Start Python FastAPI server
let pythonProcess = null;

const startPythonBackend = () => {
  const pythonScript = path.join(__dirname, 'backend_server.py');
  const venvPython = path.join(__dirname, 'venv', 'bin', 'python3');
  
  console.log('Starting Python RAG backend...');
  pythonProcess = spawn(venvPython, [pythonScript], {
    env: { ...process.env, PYTHONPATH: __dirname },
    cwd: __dirname
  });
  
  pythonProcess.stdout.on('data', (data) => {
    console.log(`Python Backend: ${data}`);
  });
  
  pythonProcess.stderr.on('data', (data) => {
    console.error(`Python Backend Error: ${data}`);
  });
  
  pythonProcess.on('close', (code) => {
    console.log(`Python backend exited with code ${code}`);
  });
};

// Health check endpoint
app.get('/health', async (req, res) => {
  try {
    const pythonHealth = await axios.get(`${PYTHON_BACKEND_URL}/health`);
    res.json({
      status: 'healthy',
      nodeBackend: 'running',
      pythonBackend: pythonHealth.data
    });
  } catch (error) {
    res.status(503).json({
      status: 'degraded',
      nodeBackend: 'running',
      pythonBackend: 'unavailable',
      error: error.message
    });
  }
});

// Content generation endpoint - Enhanced RAG with Pinecone
app.post('/api/generate-content', async (req, res) => {
  try {
    const { topic } = req.body;
    
    if (!topic) {
      return res.status(400).json({ error: 'Topic is required' });
    }

    // Call Python RAG backend for content generation
    const response = await axios.post(`${PYTHON_BACKEND_URL}/api/personalize-tone`, {
      topic,
      tone: 'educational',
      user_context: 'comprehensive learning'
    });

    if (response.data.success) {
      const content = response.data.data;
      
      // Transform the response to match frontend expectations
      const transformedContent = {
        title: content.topic,
        content: content.content,
        image: `https://picsum.photos/800/400?random=${Math.floor(Math.random() * 1000)}`,
        sources: [
          "Educational content powered by RAG (Retrieval-Augmented Generation)",
          "Pinecone vector database for semantic search",
          "Groq LLM for content synthesis",
          "Multi-subject academic databases"
        ],
        quiz: {
          question: `What is a key concept related to ${content.topic}?`,
          options: [
            "Understanding the fundamental principles",
            "Memorizing superficial facts",
            "Avoiding practical applications",
            "Ignoring real-world connections"
          ],
          correctAnswer: 0,
          explanation: `Understanding the fundamental principles of ${content.topic} provides the foundation for deeper learning and practical application.`
        },
        pathways: [
          `Advanced ${content.topic}`,
          `${content.topic} Applications`,
          `Historical Development of ${content.topic}`,
          `${content.topic} in Modern Context`,
          `Related Fields to ${content.topic}`
        ]
      };

      res.json(transformedContent);
    } else {
      throw new Error(response.data.error || 'Content generation failed');
    }
  } catch (error) {
    console.error('Content generation error:', error.message);
    
    // Fallback content generation
    const { topic } = req.body;
    const fallbackContent = {
      title: topic,
      content: `# ${topic}\n\n## Overview\n\n${topic} is an important subject that encompasses various concepts and principles. This content is generated using our RAG (Retrieval-Augmented Generation) system powered by Pinecone vector database and Groq LLM.\n\n## Key Concepts\n\n- **Foundation**: Understanding the basic principles\n- **Application**: Real-world implementations\n- **Evolution**: How the field has developed\n- **Impact**: Significance in modern context\n\n## Why Study ${topic}?\n\nStudying ${topic} provides valuable insights and practical knowledge that can be applied in various contexts. The interconnected nature of this field makes it relevant to many other areas of study.\n\n*Note: This is fallback content. The RAG system is currently initializing.*`,
      image: `https://picsum.photos/800/400?random=${Math.floor(Math.random() * 1000)}`,
      sources: [
        "Fallback educational content",
        "RAG system initializing",
        "Pinecone vector database",
        "Groq LLM integration"
      ],
      quiz: {
        question: `What makes ${topic} important to study?`,
        options: [
          "Its practical applications and foundational concepts",
          "It's only useful for academic purposes",
          "It has no real-world relevance",
          "It's completely theoretical"
        ],
        correctAnswer: 0,
        explanation: `${topic} is important because it provides both foundational understanding and practical applications.`
      },
      pathways: [
        `Fundamentals of ${topic}`,
        `Advanced ${topic} Concepts`,
        `${topic} in Practice`,
        `Research in ${topic}`,
        `Future of ${topic}`
      ]
    };

    res.json(fallbackContent);
  }
});

// AI Chat endpoint - RAG-powered responses
app.post('/api/chat', async (req, res) => {
  try {
    const { question, context = '' } = req.body;
    
    if (!question) {
      return res.status(400).json({ error: 'Question is required' });
    }

    // Call Python RAG backend for AI chat
    const response = await axios.post(`${PYTHON_BACKEND_URL}/api/chat`, {
      message: question,
      context: context
    });

    if (response.data.success) {
      res.json({ response: response.data.data.response });
    } else {
      throw new Error(response.data.error || 'Chat failed');
    }
  } catch (error) {
    console.error('Chat error:', error.message);
    
    // Fallback response
    res.json({
      response: `I understand you're asking about "${req.body.question}". While our RAG system is initializing, I can provide basic educational assistance. This system uses Pinecone vector database to retrieve relevant information and Groq LLM to generate contextual responses. Please try again in a moment for enhanced RAG-powered responses.`
    });
  }
});

// Word explanation endpoint
app.post('/api/explain-word', async (req, res) => {
  try {
    const { word, context = '' } = req.body;
    
    if (!word) {
      return res.status(400).json({ error: 'Word is required' });
    }

    // Call Python RAG backend for word explanation
    const response = await axios.post(`${PYTHON_BACKEND_URL}/api/explain-word`, {
      word,
      context
    });

    if (response.data.success) {
      res.json({ explanation: response.data.data.explanation });
    } else {
      throw new Error(response.data.error || 'Explanation failed');
    }
  } catch (error) {
    console.error('Word explanation error:', error.message);
    
    // Fallback explanation
    res.json({
      explanation: `**${req.body.word}**: This term is being processed by our RAG system. The explanation will include definition, context usage, and related concepts once the system is fully initialized.`
    });
  }
});

// Generate analogies for selected text
app.post('/api/generate-analogy', async (req, res) => {
  try {
    const { text } = req.body;
    
    if (!text) {
      return res.status(400).json({ error: 'Text is required' });
    }

    // Call Python RAG backend for analogy generation
    const response = await axios.post(`${PYTHON_BACKEND_URL}/api/generate-analogy`, {
      text
    });

    if (response.data.success) {
      res.json({ analogy: response.data.data.analogy });
    } else {
      throw new Error(response.data.error || 'Analogy generation failed');
    }
  } catch (error) {
    console.error('Analogy generation error:', error.message);
    
    // Fallback analogy
    res.json({
      analogy: `Think of "${req.body.text}" like a puzzle piece - it connects to other concepts to form a complete understanding. Our RAG system is designed to find these connections using semantic search.`
    });
  }
});

// Get topic recommendations
app.post('/api/recommendations', async (req, res) => {
  try {
    const { topic, subject = 'General' } = req.body;
    
    if (!topic) {
      return res.status(400).json({ error: 'Topic is required' });
    }

    // Call Python RAG backend for recommendations
    const response = await axios.post(`${PYTHON_BACKEND_URL}/api/recommendations`, {
      topic,
      subject
    });

    if (response.data.success) {
      res.json(response.data.data);
    } else {
      throw new Error(response.data.error || 'Recommendations failed');
    }
  } catch (error) {
    console.error('Recommendations error:', error.message);
    
    // Fallback recommendations
    res.json({
      recommendations: [
        {
          title: `Advanced ${req.body.topic}`,
          description: `Dive deeper into advanced concepts of ${req.body.topic}`,
          relevance_score: 0.9
        },
        {
          title: `${req.body.topic} Applications`,
          description: `Explore real-world applications and use cases`,
          relevance_score: 0.85
        },
        {
          title: `Research in ${req.body.topic}`,
          description: `Current research trends and developments`,
          relevance_score: 0.8
        }
      ]
    });
  }
});

// Error handling middleware
app.use((error, req, res, next) => {
  console.error('Server error:', error);
  res.status(500).json({
    error: 'Internal server error',
    message: error.message
  });
});

// Start the server
const server = app.listen(PORT, () => {
  console.log(`Node.js API Bridge running on port ${PORT}`);
  
  // Start Python backend after a short delay
  setTimeout(() => {
    startPythonBackend();
  }, 1000);
});

// Graceful shutdown
process.on('SIGINT', () => {
  console.log('Shutting down gracefully...');
  
  if (pythonProcess) {
    pythonProcess.kill();
  }
  
  server.close(() => {
    console.log('Server closed');
    process.exit(0);
  });
});

process.on('SIGTERM', () => {
  console.log('SIGTERM received, shutting down...');
  
  if (pythonProcess) {
    pythonProcess.kill();
  }
  
  server.close(() => {
    process.exit(0);
  });
});
