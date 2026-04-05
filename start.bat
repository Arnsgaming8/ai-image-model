@echo off
REM Start the AI Image Generation Server on Windows

echo Starting Local AI Image Generation Server...
echo First run will download models (~4GB)
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found
    exit /b 1
)

REM Check for GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

echo.
echo Server will start at http://localhost:8000
echo API docs at http://localhost:8000/docs
echo.

python server.py
