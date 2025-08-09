# 🎓 AI Adaptive Learning System

> A clean, production-ready AI-powered adaptive learning platform with RAG (Retrieval-Augmented Generation) capabilities.

## 🚀 Features

- **🤖 AI-Powered Content Generation** - Dynamic educational content using Groq LLM
- **💬 Interactive Chat System** - Context-aware AI tutoring
- **📚 Multi-Subject Support** - Physics, Chemistry, Biology, and more
- **🎯 Personalized Learning** - Tone and difficulty adaptation
- **🔍 Smart Word Explanations** - Context-aware definitions
- **🌉 Analogy Generation** - Complex concepts made simple
- **📈 Learning Recommendations** - AI-suggested learning paths
- **⚡ RAG Architecture** - Retrieval-Augmented Generation for accurate responses

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐
│   Frontend      │◄──►│  Node.js Bridge  │
│   (Port 3000)   │    │   (Port 3001)    │
└─────────────────┘    └──────────┬───────┘
                                  │
                       ┌──────────▼───────┐
                       │  Python FastAPI  │
                       │   (Port 8000)    │
                       └──────────┬───────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │     AI/ML Services        │
                    │  • Groq LLM              │
                    │  • Vector Databases      │
                    │  • RAG Pipeline          │
                    └───────────────────────────┘
```

## 🛠️ Quick Start

### Prerequisites
- Node.js (v16+)
- Python 3.9+
- Groq API Key ([Get one here](https://groq.com))

### 1️⃣ Clone & Setup
```bash
git clone https://github.com/mihirdhankani/adaptive-learning-clean.git
cd adaptive-learning-clean

# Copy environment template
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 2️⃣ One-Command Start
```bash
chmod +x start.sh
./start.sh
```

### 3️⃣ Manual Setup (Alternative)
```bash
# Install Node.js dependencies
npm install

# Setup Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start the system
node server.js
```

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/health` | GET | System health check |
| `/api/generate-content` | POST | Generate educational content |
| `/api/chat` | POST | AI chat interaction |
| `/api/explain-word` | POST | Explain words/concepts |
| `/api/generate-analogy` | POST | Create analogies |
| `/api/recommendations` | POST | Get learning recommendations |

### 📝 Example Usage

```bash
# Generate content
curl -X POST http://localhost:3001/api/generate-content \
  -H "Content-Type: application/json" \
  -d '{"topic": "photosynthesis"}'

# Chat with AI
curl -X POST http://localhost:3001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain quantum mechanics simply"}'
```

## 🔧 Configuration

### Environment Variables
```bash
# Required
GROQ_API_KEY=your_groq_api_key_here

# Optional (for vector database features)
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=your_pinecone_environment

# Server Configuration
PORT=3001
PYTHON_BACKEND_PORT=8000
```

## ⭐ Star this repo if it helps you learn better!
