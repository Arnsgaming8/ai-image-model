"""
Local AI Image Generation Server
Provides REST API for text-to-image generation using Stable Diffusion
"""

import io
import base64
import hashlib
import os
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# Configuration
DEFAULT_MODEL = "runwayml/stable-diffusion-v1-5"
MODELS_DIR = os.environ.get("AI_MODELS_DIR", "./models")
CACHE_DIR = os.environ.get("AI_CACHE_DIR", "./cache")
DEFAULT_STEPS = 20
DEFAULT_GUIDANCE = 7.5
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512

# Global model cache
_pipe = None
_current_model_id = None

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="Text prompt for image generation")
    negative_prompt: Optional[str] = Field("", max_length=1000, description="Negative prompt")
    width: int = Field(DEFAULT_WIDTH, ge=256, le=1024, description="Image width")
    height: int = Field(DEFAULT_HEIGHT, ge=256, le=1024, description="Image height")
    num_inference_steps: int = Field(DEFAULT_STEPS, ge=1, le=100, description="Number of denoising steps")
    guidance_scale: float = Field(DEFAULT_GUIDANCE, ge=1.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    model_id: Optional[str] = Field(None, description="HuggingFace model ID to use")
    format: str = Field("png", pattern="^(png|jpeg|webp)$", description="Output image format")


class GenerateResponse(BaseModel):
    success: bool
    image_base64: Optional[str] = None
    seed: Optional[int] = None
    model: str
    inference_time_ms: Optional[float] = None
    error: Optional[str] = None


def load_model(model_id: str = DEFAULT_MODEL):
    """Load Stable Diffusion model into memory."""
    global _pipe, _current_model_id
    
    if _pipe is not None and _current_model_id == model_id:
        return _pipe
    
    # Clear previous model to free memory
    if _pipe is not None:
        del _pipe
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Load new model
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        safety_checker=None,  # Disable safety checker for local use
        cache_dir=CACHE_DIR
    )
    
    # Use faster scheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++"
    )
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    
    # Enable memory efficient attention on CUDA
    if torch.cuda.is_available():
        pipe.enable_attention_slicing()
        try:
            pipe.enable_vae_slicing()
        except:
            pass
    
    _pipe = pipe
    _current_model_id = model_id
    
    return _pipe


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup: load default model
    print(f"Loading default model: {DEFAULT_MODEL}")
    load_model(DEFAULT_MODEL)
    print("Model loaded. Server ready.")
    yield
    # Shutdown: cleanup
    global _pipe
    if _pipe is not None:
        del _pipe
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


app = FastAPI(
    title="Local AI Image Generation API",
    description="REST API for local text-to-image generation using Stable Diffusion",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {
        "service": "Local AI Image Generation API",
        "version": "1.0.0",
        "endpoints": {
            "generate": "POST /generate",
            "health": "GET /health",
            "models": "GET /models"
        }
    }


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": _pipe is not None,
        "current_model": _current_model_id,
        "cuda_available": torch.cuda.is_available()
    }


@app.get("/models")
def list_models():
    """List available models."""
    return {
        "current_model": _current_model_id,
        "available_models": [
            "runwayml/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1",
            "nota-ai/bk-sdm-small",  # Smaller, faster model
            "nota-ai/bk-sdm-tiny"    # Even smaller
        ],
        "custom_models_dir": MODELS_DIR
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    """Generate image from text prompt."""
    import time
    
    try:
        start_time = time.time()
        
        # Load model if different one requested
        model_id = request.model_id or DEFAULT_MODEL
        pipe = load_model(model_id)
        
        # Set seed for reproducibility
        generator = torch.Generator(device=pipe.device)
        seed = request.seed if request.seed is not None else generator.seed()
        generator.manual_seed(seed)
        
        # Generate image
        result = pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt or None,
            width=request.width,
            height=request.height,
            num_inference_steps=request.num_inference_steps,
            guidance_scale=request.guidance_scale,
            generator=generator
        )
        
        image = result.images[0]
        inference_time = (time.time() - start_time) * 1000
        
        # Convert to base64
        buffer = io.BytesIO()
        if request.format == "jpeg":
            image = image.convert("RGB")
            image.save(buffer, format="JPEG", quality=95)
            mime = "image/jpeg"
        elif request.format == "webp":
            image = image.convert("RGB")
            image.save(buffer, format="WEBP", quality=95)
            mime = "image/webp"
        else:
            image.save(buffer, format="PNG")
            mime = "image/png"
        
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        return GenerateResponse(
            success=True,
            image_base64=f"data:{mime};base64,{image_base64}",
            seed=seed,
            model=model_id,
            inference_time_ms=inference_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/generate/stream")
def generate_stream(
    prompt: str,
    negative_prompt: str = "",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    steps: int = DEFAULT_STEPS,
    guidance: float = DEFAULT_GUIDANCE,
    seed: Optional[int] = None,
    model_id: Optional[str] = None,
    fmt: str = "png"
):
    """Stream generated image directly."""
    try:
        model_id = model_id or DEFAULT_MODEL
        pipe = load_model(model_id)
        
        generator = torch.Generator(device=pipe.device)
        seed = seed if seed is not None else generator.seed()
        generator.manual_seed(seed)
        
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator
        )
        
        image = result.images[0]
        
        buffer = io.BytesIO()
        if fmt == "jpeg":
            image = image.convert("RGB")
            image.save(buffer, format="JPEG", quality=95)
            mime = "image/jpeg"
        elif fmt == "webp":
            image = image.convert("RGB")
            image.save(buffer, format="WEBP", quality=95)
            mime = "image/webp"
        else:
            image.save(buffer, format="PNG")
            mime = "image/png"
        
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type=mime)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
