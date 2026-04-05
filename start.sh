#!/bin/bash
# Start the AI Image Generation Server

echo "Starting Local AI Image Generation Server..."
echo "First run will download models (~4GB)"
echo ""

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "Error: Python not found"
    exit 1
fi

# Check for GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

echo ""
echo "Server will start at http://localhost:8000"
echo "API docs at http://localhost:8000/docs"
echo ""

python server.py
