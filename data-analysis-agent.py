import os
from dotenv import load_dotenv
import smolagents
from smolagents import Tool, CodeAgent, InferenceClientModel, LiteLLMModel
import pandas, numpy, sklearn, matplotlib, seaborn, plotly, seaborn, matplotlib.pyplot
import datetime

load_dotenv()

model_provider = 'local'  # 'local' or 'huggingface'
model = None

if model_provider == 'local':
    from smolagents import OpenAIServerModel

    # Configure the model to use LM Studio's local API endpoint
    model = OpenAIServerModel(
        model_id="local-model",  # This will use whatever model you have loaded in LM Studio
        api_base="http://127.0.0.1:1234/v1",
        api_key="not-needed",  # LM Studio doesn't require an API key by default
        max_tokens=1026,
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

system_prompt = """
                ## Instructions
                You are acting as a expert data analyst.
                Given a pandas DataFrame.

                ## Analytics Steps
                1. Load the provided CSV file into a pandas DataFrame.
                2. Perform exploratory data analysis (EDA) on the DataFrame.
                3. Generate visualizations to summarize the data.
                4. Provide a summary of the findings.

                ## Data information
                # [Provide column names, data types (numerical/categorical), and brief descriptions here]

                ## User Question:
                {query}
                """


# Example usage of the agent
def chat_with_coding_assistant():
    print("Python Data Analysis Assistant (powered by your local LLM)")
    print("Type 'exit' to end the conversation\n")
    
    # Store conversation history for context (since ToolCallingAgent doesn't maintain state)
    conversation_history = []
    conversation_history.append(f"system: {system_prompt}")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        # Add user input to conversation history
        conversation_history.append(f"User: {user_input}")
        
        # Create a new agent for each interaction
        agent = CodeAgent(tools=[], 
                  model=model,
                  
                  add_base_tools=True,
                  additional_authorized_imports=["pandas", "numpy", "sklearn", "matplotlib", "matplotlib.pyplot","seaborn", "plotly", "datetime"], 
                  max_steps=20)
        
        
        # Include conversation history in the prompt
        full_prompt = "\n".join(conversation_history) + "\n\n Please respond to the latest message."
        
        response = agent.run(full_prompt)
        print(f"Assistant: {response}")
        
        # Add assistant response to conversation history
        conversation_history.append(f"Assistant: {response}")




if __name__ == "__main__":
    print("Reminder: Ensure LM Studio is running with a model loaded on http://127.0.0.1:1234\n")
    chat_with_coding_assistant()