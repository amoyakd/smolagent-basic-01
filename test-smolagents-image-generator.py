import os

##from rich.prompt import result

from smolagents import Tool
from gradio_client import Client

# client = Client("black-forest-labs/FLUX.1-schnell")
# client.view_api()

# Wrapper class for the image generation tool
# To skip Tool.from_space, we can create a custom Tool class that uses the Gradio Client directly.
# and explicitly sets the 'token' parameter for self.client which HF repo still incorrectly calls as hf_token
# This is a workaround for the issue where the token is not being passed correctly to the Gradio Client when using Tool.from_space.
class ImageGeneratorTool(Tool):
    name = "image_generator"
    description = "Generate an image from a prompt"
    inputs = {"prompt": {"type": "string", "description": "The image prompt"}}
    output_type = "image"

    def __init__(self):
        super().__init__()
        hf_token = os.getenv("HF_API_TOKEN")
        self.client = Client("black-forest-labs/FLUX.1-schnell", token=hf_token)

    def forward(self, prompt: str):
        result, seed = self.client.predict(
            prompt=prompt,
            seed=0,
            randomize_seed=True,
            width=1024,
            height=1024,
            num_inference_steps=4,
            api_name="/infer",
        )
        # result is a dict like {"path": "...", "url": "...", ...}
        if isinstance(result, dict):
            return result["path"] # local file path to the generated image
        
        return result  # result is already a path to the generated image

image_generation_tool = ImageGeneratorTool()
image_path = image_generation_tool("A cat eating a pumplin cake")
print(f"Generated image saved at: {image_path}")

# from PIL import Image
# Image.open(image_path).show()

# equivalent to a double click on the image file in Windows
os.startfile(image_path)