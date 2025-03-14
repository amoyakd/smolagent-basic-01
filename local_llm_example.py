import os
from smolagents import OpenAIServerModel, ToolCallingAgent

# Configure the model to use LM Studio's local API endpoint
# LM Studio typically runs on http://localhost:1234/v1
model = OpenAIServerModel(
    model_id="local-model",  # This can be any name, LM Studio will use whatever model you have loaded
    api_base="http://localhost:1234/v1",  # Default LM Studio API endpoint
    api_key="not-needed",  # LM Studio doesn't require an API key by default
)

# Create a simple agent using the local model
agent = ToolCallingAgent(
    name="LocalLLMAgent",
    model=model,
    tools=[],  # Empty list of tools
)

# Example conversation with the agent
response = agent.run("Hello! Can you tell me what you are and how you're running?")
print(f"Agent response: {response}")

# You can continue the conversation with a new agent instance
# Note: ToolCallingAgent doesn't maintain conversation state between runs
agent2 = ToolCallingAgent(
    name="LocalLLMAgent",
    model=model,
    tools=[],  # Empty list of tools
)
response = agent2.run("What are some advantages of running LLMs locally?")
print(f"Agent response: {response}")

# Note: Make sure LM Studio is running with a model loaded before executing this script
print("\nReminder: Ensure LM Studio is running with a model loaded on http://localhost:1234") 