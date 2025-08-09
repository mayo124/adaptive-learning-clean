#!/bin/bash

echo "🚀 Starting Adaptive Learning System..."

# Check if .env exists
if [ ! -f .env ]; then
    echo "❌ .env file not found. Please copy .env.example to .env and add your API keys."
    exit 1
fi

# Check if node_modules exists
if [ ! -d node_modules ]; then
    echo "📦 Installing Node.js dependencies..."
    npm install
fi

# Check if Python virtual environment exists
if [ ! -d venv ]; then
    echo "🐍 Creating Python virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo "✅ Starting servers..."
echo "📡 Node.js API Bridge: http://localhost:3001"
echo "🔬 Python FastAPI Backend: http://localhost:8000"
echo ""
echo "Press Ctrl+C to stop the servers"

node server.js
