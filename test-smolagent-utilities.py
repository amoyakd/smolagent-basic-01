####
## THese code snippets are from smolagents guided tour
####
import os

import smolagents

from smolagents import tool
from smolagents import CodeAgent, InferenceClientModel, WebSearchTool
from huggingface_hub import InferenceClient, list_models
from dotenv import load_dotenv

@tool
def model_download_tool(task: str) -> str:
    """
    This is a tool that returns the most downloaded model of a given task on the Hugging Face Hub.
    It returns the name of the checkpoint.

    Args:
        task: The task for which to get the download count.
    """
    most_downloaded_model = next(iter(list_models(filter=task, sort="downloads")))
    return most_downloaded_model.id


# Wrapper for
from smolagents import Tool
from gradio_client import Client

class ImageGeneratorTool(Tool):
    name = "image_generator"
    description = "Generate an image from a prompt"
    inputs = {"prompt": {"type": "string", "description": "The image prompt"}}
    output_type = "image"

    def __init__(self):
        super().__init__()
        self.client = Client("black-forest-labs/FLUX.1-schnell")  # add token="..." if needed

    def forward(self, prompt: str):
        result = self.client.predict(prompt, api_name="/infer")
        return result    


if __name__ == "__main__":
    print("test smolagent-utilities.py")
    task = "code-generation"

    # most_downloaded_model = next(iter(list_models(filter=task, sort="downloads")))
    # print(most_downloaded_model.id)


    ### Multi-agent example
    load_dotenv()

    hugging_face_api_token = os.getenv("HF_API_TOKEN")
    if not hugging_face_api_token:
        raise RuntimeError("HF_API_TOKEN is not set in the environment or .env file")

    model = InferenceClientModel(
        token=hugging_face_api_token,
        model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",  # You can change this to any model you want to use
    )

    web_agent = CodeAgent(
        tools=[WebSearchTool()],
        model=model,
        name="web_search_agent",
        description="Runs web searches for you. Give it your query as an argument."
    )

    manager_agent = CodeAgent(
        tools=[], model=model, managed_agents=[web_agent]
    )

    # manager_agent.run("Who is the CEO of Hugging Face?")


    # image generation example with Gradio UI
    from smolagents import (
        load_tool,
        CodeAgent,
        InferenceClientModel,
        GradioUI
    )

    # Import tool from Hub
    # image_generation_tool = load_tool(
    #     "m-ric/text-to-image",
    #     token=hugging_face_api_token,
    #     trust_remote_code=True,
    # )
    # image_generation_tool.client = InferenceClient(
    #     provider="hf-inference",
    #     token=hugging_face_api_token,
    # )

    #model = InferenceClientModel(model_id=model_id)

    # Initialize the agent with the image generation tool
    #agent = CodeAgent(tools=[image_generation_tool], model=model)

    # GradioUI(agent).launch()

    
    ## Example of planning with multiple tools
    from smolagents import load_tool, WebSearchTool

    # Import tool from Hub
    image_generation_tool = load_tool("m-ric/text-to-image", trust_remote_code=True)

    search_tool = WebSearchTool()

    agent = CodeAgent(
        tools=[search_tool, image_generation_tool],
        model=InferenceClientModel(model_id="Qwen/Qwen2.5-72B-Instruct", token=hugging_face_api_token,),
        planning_interval=3 # This is where you activate planning!
    )

    # Run it!
    # result = agent.run(
    #     "How long would a cheetah at full speed take to run the length of Pont Alexandre III?",
    # )


    ## Example of image generation tool by importing a Space
    from smolagents import Tool

    

    image_generation_tool = ImageGeneratorTool()
    # image_generation_tool = Tool.from_space(
    #     "black-forest-labs/FLUX.1-schnell",
    #     name="image_generator",
    #     description="Generate an image from a prompt",
    # )

    image_generation_tool("A sunny beach")
