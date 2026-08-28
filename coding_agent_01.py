import os
from dotenv import load_dotenv
import matplotlib.pyplot

from smolagents import CodeAgent, InferenceClientModel

#model_provider = 'local' # alternate value is 'huggingface' if you want to use a Hugging Face model instead of a local model
model_provider = 'huggingface' # alternate value is 'local' if you want to use a local model instead of a Hugging Face model
model = None

if model_provider == 'local':
    from smolagents import OpenAIServerModel

    # Configure the model to use LM Studio's local API endpoint
    model = OpenAIServerModel(
        model_id="local-model",  # This will use whatever model you have loaded in LM Studio
        api_base="http://127.0.0.1:1234/v1",
        api_key="not-needed",  # LM Studio doesn't require an API key by default
        max_tokens=512,
        temperature=0.2,
        extra_body={"enable_thinking": False},
    )
else:
    # Configure the model to use Hugging Face's API
    load_dotenv()
    hugging_face_api_token = os.getenv("HF_API_TOKEN")
    if not hugging_face_api_token:
        raise RuntimeError("HF_API_TOKEN is not set in the environment or .env file")

    model = InferenceClientModel(
        token=hugging_face_api_token,
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",  # You can change this to any model you want to use
    )
    
agent = CodeAgent(tools=[], 
                  model=model, 
                  additional_authorized_imports=["numpy", "matplotlib.pyplot"], 
                  max_steps=3)

if __name__ == "__main__":
    agent.run("""
        Plot a sine wave using matplotlib and numpy. 
        The x values should range from 0 to 2π, and the y values should be the sine of the x values. 
        Include appropriate labels for the axes and a title for the plot.
        """)