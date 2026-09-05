from phoenix.otel import register
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from dotenv import load_dotenv
import os

register()
SmolagentsInstrumentor().instrument()

from smolagents import (
    CodeAgent,
    ToolCallingAgent,
    WebSearchTool,
    VisitWebpageTool,
    InferenceClientModel,
)

load_dotenv()
hugging_face_api_token = os.getenv("HF_API_TOKEN")
if not hugging_face_api_token:
    raise RuntimeError("HF_API_TOKEN is not set in the environment or .env file")

model = InferenceClientModel(
    token=hugging_face_api_token,
    model_id="Qwen/Qwen3-Coder-30B-A3B-Instruct",  # You can change this to any model you want to use
)

search_agent = ToolCallingAgent(
    tools=[WebSearchTool(), VisitWebpageTool()],
    model=model,
    name="search_agent",
    description="This is an agent that can do web search.",
)

manager_agent = CodeAgent(
    tools=[],
    model=model,
    managed_agents=[search_agent],
    
)
manager_agent.run(
    "If the US keeps its 2024 growth rate, how many years will it take for the GDP to double?"
)