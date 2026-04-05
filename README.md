# Local AI Image Generation API

A self-hosted REST API for generating images using Stable Diffusion. Easy to integrate with other GitHub projects via HTTP or the provided Python client.

## Features

- **Local inference** - No API keys, no rate limits, complete privacy
- **REST API** - Standard HTTP endpoints for any language/framework
- **Python SDK** - Simple client library for quick integration
- **GPU/CPU support** - CUDA acceleration when available, CPU fallback
- **Multiple models** - Support for SD 1.5, 2.1, and distilled variants

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the server

```bash
python server.py
```

First run downloads the model (~4GB). Server starts at `http://localhost:8000`.

### 3. Generate an image

**Using the Python client:**
```python
from client import generate_image

image = generate_image("a red apple on a wooden table")
image.save("output.png")
```

**Using HTTP API:**
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red apple", "width": 512, "height": 512}' \
  --output result.json
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Server health status |
| `/models` | GET | Available models |
| `/generate` | POST | Generate image (returns base64) |
| `/generate/stream` | GET | Generate image (returns raw image) |

### POST /generate

Request body:
```json
{
  "prompt": "a beautiful mountain landscape",
  "negative_prompt": "blurry, low quality",
  "width": 512,
  "height": 512,
  "num_inference_steps": 20,
  "guidance_scale": 7.5,
  "seed": 42,
  "format": "png"
}
```

Response:
```json
{
  "success": true,
  "image_base64": "data:image/png;base64,iVBORw0KGgo...",
  "seed": 42,
  "model": "runwayml/stable-diffusion-v1-5",
  "inference_time_ms": 2500
}
```

## Python Client Usage

```python
from client import ImageGenerationClient

client = ImageGenerationClient("http://localhost:8000")

# Simple generation
image = client.generate_image("a cute cat")
image.save("cat.png")

# Advanced options
image = client.generate_image(
    prompt="futuristic cityscape at night",
    negative_prompt="blurry, dark, low quality",
    width=768,
    height=512,
    steps=30,
    guidance_scale=8.0,
    seed=12345
)

# Check health
health = client.health_check()
print(f"CUDA available: {health['cuda_available']}")
```

## Integration Examples

### JavaScript/TypeScript
```typescript
const response = await fetch('http://localhost:8000/generate', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ prompt: 'sunset over ocean' })
});
const data = await response.json();
// data.image_base64 contains the image
```

### cURL
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "aurora borealis"}'
```

## Integration into Other Projects

### Method 1: Add as a Submodule (Recommended for Git projects)

Add this repo as a submodule to your project:

```bash
cd your-project
git submodule add https://github.com/yourusername/ai-image-model.git ai-image-model
cd ai-image-model
pip install -r requirements.txt
```

Then in your project code:
```python
import sys
sys.path.insert(0, "./ai-image-model")
from client import generate_image

image = generate_image("a robot reading a book")
```

### Method 2: Copy Client File Only

For minimal dependencies, just copy `client.py` to your project:

```bash
cp /path/to/ai-image-model/client.py your-project/ai_client.py
```

Install minimal requirements:
```bash
pip install Pillow requests
```

Use in your project:
```python
from ai_client import ImageGenerationClient

client = ImageGenerationClient("http://localhost:8000")
image = client.generate_image("space station")
```

### Method 3: HTTP Integration (Any Language)

No SDK needed - just HTTP requests. See language examples below.

### Python Project Integration

**Option A: Import as module (if same environment)**
```python
# In your project's settings/config
AI_SERVER_URL = "http://localhost:8000"

# In your generation module
from ai_image_model.client import ImageGenerationClient

class MyAppImageGenerator:
    def __init__(self, server_url=None):
        self.client = ImageGenerationClient(server_url or "http://localhost:8000")
    
    def create_thumbnail(self, description):
        return self.client.generate_image(
            prompt=f"{description}, minimalist icon style",
            width=256,
            height=256,
            steps=15
        )
```

**Option B: Service wrapper with fallback**
```python
import requests
from PIL import Image

class ImageService:
    def __init__(self, server_url="http://localhost:8000"):
        self.url = server_url
        self.available = self._check_health()
    
    def _check_health(self):
        try:
            r = requests.get(f"{self.url}/health", timeout=2)
            return r.json().get("model_loaded", False)
        except:
            return False
    
    def generate(self, prompt, **kwargs):
        if not self.available:
            raise RuntimeError("AI server not available. Start with: python server.py")
        
        response = requests.post(
            f"{self.url}/generate",
            json={"prompt": prompt, **kwargs},
            timeout=120
        )
        
        data = response.json()
        if not data.get("success"):
            raise RuntimeError(data.get("error", "Generation failed"))
        
        # Convert base64 to PIL Image
        import base64, io
        img_data = data["image_base64"].split(",")[1]
        return Image.open(io.BytesIO(base64.b64decode(img_data)))
```

### JavaScript/Node.js Integration

```javascript
// imageService.js
class ImageGenerationService {
  constructor(serverUrl = 'http://localhost:8000') {
    this.baseUrl = serverUrl;
  }

  async generate(prompt, options = {}) {
    const response = await fetch(`${this.baseUrl}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        width: options.width || 512,
        height: options.height || 512,
        ...options
      })
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    
    const data = await response.json();
    return {
      base64: data.image_base64,
      seed: data.seed,
      timeMs: data.inference_time_ms
    };
  }

  async saveToFile(prompt, filepath, options = {}) {
    const fs = require('fs').promises;
    const result = await this.generate(prompt, options);
    const buffer = Buffer.from(result.base64.split(',')[1], 'base64');
    await fs.writeFile(filepath, buffer);
    return filepath;
  }
}

module.exports = ImageGenerationService;
```

### React/Frontend Integration

```jsx
// useImageGeneration.js
import { useState, useCallback } from 'react';

export function useImageGeneration(serverUrl = 'http://localhost:8000') {
  const [loading, setLoading] = useState(false);
  const [image, setImage] = useState(null);
  const [error, setError] = useState(null);

  const generate = useCallback(async (prompt, options = {}) => {
    setLoading(true);
    setError(null);
    
    try {
      const res = await fetch(`${serverUrl}/generate/stream?prompt=${encodeURIComponent(prompt)}`);
      if (!res.ok) throw new Error('Generation failed');
      
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      setImage(url);
      return url;
    } catch (err) {
      setError(err.message);
      throw err;
    } finally {
      setLoading(false);
    }
  }, [serverUrl]);

  return { generate, image, loading, error };
}
```

### Docker Integration

```dockerfile
# In your project's Dockerfile
FROM python:3.10-slim

# Copy and install AI model
COPY ai-image-model /app/ai-image-model
RUN pip install -r /app/ai-image-model/requirements.txt

# Start server as background service
CMD python /app/ai-image-model/server.py & \
    sleep 30 && \
    python your_app.py
```

### GitHub Actions Integration

```yaml
# .github/workflows/generate-images.yml
name: Generate Images
on: [workflow_dispatch]

jobs:
  generate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup AI Server
        run: |
          pip install -r ai-image-model/requirements.txt
          python ai-image-model/server.py &
          sleep 60  # Wait for model download
      
      - name: Generate Images
        run: python your_script_that_uses_client.py
```

## Models

Default: `runwayml/stable-diffusion-v1-5`

Available options:
- `runwayml/stable-diffusion-v1-5` - Standard SD 1.5 (4GB)
- `stabilityai/stable-diffusion-2-1` - SD 2.1 (5GB)
- `nota-ai/bk-sdm-small` - Smaller, faster (~1GB)
- `nota-ai/bk-sdm-tiny` - Minimal, fastest (~300MB)

Specify in request:
```json
{"prompt": "hello", "model_id": "nota-ai/bk-sdm-small"}
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `AI_MODELS_DIR` | Custom model storage path |
| `AI_CACHE_DIR` | HuggingFace cache directory |

## Hardware Notes

- **GPU**: First generation takes ~10-30s, subsequent ~2-5s at 512x512
- **CPU**: Generation takes ~2-5 minutes depending on hardware
- **Memory**: Minimum 8GB RAM (16GB+ recommended)

## License

MIT - Use freely in your projects.
