"""
Client SDK for Local AI Image Generation API
Easy integration for other Python projects
"""

import base64
import io
import requests
from typing import Optional, Union
from PIL import Image


class ImageGenerationClient:
    """Client for connecting to local AI image generation server."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
    
    def health_check(self) -> dict:
        """Check if server is healthy."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def list_models(self) -> dict:
        """Get list of available models."""
        response = self.session.get(f"{self.base_url}/models")
        response.raise_for_status()
        return response.json()
    
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        model_id: Optional[str] = None,
        format: str = "png"
    ) -> dict:
        """
        Generate image from text prompt.
        
        Returns dict with:
        - success: bool
        - image_base64: base64 encoded image with data URI
        - seed: seed used
        - model: model ID used
        - inference_time_ms: time taken
        """
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "model_id": model_id,
            "format": format
        }
        
        response = self.session.post(
            f"{self.base_url}/generate",
            json=payload,
            timeout=300
        )
        response.raise_for_status()
        return response.json()
    
    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        model_id: Optional[str] = None,
        format: str = "png"
    ) -> Image.Image:
        """
        Generate and return PIL Image directly.
        
        Example:
            client = ImageGenerationClient()
            image = client.generate_image("a red apple")
            image.save("apple.png")
        """
        result = self.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            model_id=model_id,
            format=format
        )
        
        if not result.get("success"):
            raise RuntimeError(f"Generation failed: {result.get('error', 'Unknown error')}")
        
        # Decode base64 image
        image_data = result["image_base64"]
        # Remove data URI prefix if present
        if ";base64," in image_data:
            image_data = image_data.split(";base64,")[1]
        
        image_bytes = base64.b64decode(image_data)
        return Image.open(io.BytesIO(image_bytes))
    
    def generate_stream(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
        guidance: float = 7.5,
        seed: Optional[int] = None,
        model_id: Optional[str] = None,
        format: str = "png"
    ) -> Image.Image:
        """
        Generate using streaming endpoint. Returns PIL Image.
        """
        params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance": guidance,
            "seed": seed,
            "model_id": model_id,
            "fmt": format
        }
        
        response = self.session.get(
            f"{self.base_url}/generate/stream",
            params=params,
            timeout=300,
            stream=True
        )
        response.raise_for_status()
        
        return Image.open(io.BytesIO(response.content))


# Convenience function for quick generation
def generate_image(
    prompt: str,
    server_url: str = "http://localhost:8000",
    **kwargs
) -> Image.Image:
    """
    One-liner to generate an image.
    
    Example:
        from ai_image_client import generate_image
        
        image = generate_image("a beautiful sunset", width=768, height=512)
        image.save("sunset.png")
    """
    client = ImageGenerationClient(server_url)
    return client.generate_image(prompt, **kwargs)
