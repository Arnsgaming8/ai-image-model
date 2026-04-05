"""Example: Using the AI Image Generation Client"""

from client import ImageGenerationClient, generate_image


def example_simple():
    """One-liner generation."""
    image = generate_image("a majestic lion in the savanna")
    image.save("lion.png")
    print("Saved: lion.png")


def example_client():
    """Using the client class with options."""
    client = ImageGenerationClient("http://localhost:8000")
    
    # Check health
    health = client.health_check()
    print(f"Server healthy: {health['status']}")
    print(f"Model loaded: {health['model_loaded']}")
    print(f"CUDA: {health['cuda_available']}")
    
    # Generate with options
    image = client.generate_image(
        prompt="cyberpunk city at night, neon lights, rain",
        negative_prompt="blurry, low quality, dark",
        width=768,
        height=512,
        steps=25,
        seed=42
    )
    image.save("cyberpunk.png")
    print("Saved: cyberpunk.png")


def example_batch():
    """Generate multiple variations."""
    client = ImageGenerationClient()
    
    prompts = [
        "red sports car on highway",
        "sunset over ocean waves",
        "mountain cabin in snow"
    ]
    
    for i, prompt in enumerate(prompts):
        image = client.generate_image(prompt)
        filename = f"image_{i+1}.png"
        image.save(filename)
        print(f"Saved: {filename}")


def example_different_models():
    """Try different model sizes."""
    client = ImageGenerationClient()
    prompt = "a cup of coffee on a desk"
    
    # Fast model (tiny)
    image = client.generate_image(prompt, model_id="nota-ai/bk-sdm-tiny", steps=10)
    image.save("coffee_tiny.png")
    
    # Quality model (full SD)
    image = client.generate_image(prompt, model_id="runwayml/stable-diffusion-v1-5", steps=25)
    image.save("coffee_full.png")


if __name__ == "__main__":
    print("Make sure server is running: python server.py")
    print("\nRunning examples...")
    
    try:
        example_simple()
        example_client()
        # example_batch()
        # example_different_models()
    except Exception as e:
        print(f"Error: {e}")
