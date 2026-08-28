import os

from smolagents import OpenAIServerModel, ToolCallingAgent, tool, CodeAgent

# Configure the model to use LM Studio's local API endpoint
model = OpenAIServerModel(
    model_id="local-model",  # This will use whatever model you have loaded in LM Studio
    api_base="http://127.0.0.1:1234/v1",  # Default LM Studio API endpoint
    api_key="not-needed",  # LM Studio doesn't require an API key by default
    max_tokens=512,
    temperature=0.2,
    extra_body={"enable_thinking": False},
)

# Define a tool that the agent can use to search for Python documentation
@tool
def search_python_docs(query: str) -> str:
    """
    Search for Python documentation based on the query.
    This is a simplified example - in a real application, you might
    use a web API or local documentation.
    
    Args:
        query: The search query
        
    Returns:
        str: Information about the Python feature
    """
    # This is a mock implementation
    python_docs = {
        "list": "Lists are used to store multiple items in a single variable. Lists are ordered, changeable, and allow duplicate values.",
        "dict": "Dictionaries are used to store data values in key:value pairs. A dictionary is a collection which is ordered, changeable and do not allow duplicates.",
        "set": "Sets are used to store multiple items in a single variable. Set is one of 4 built-in data types in Python used to store collections of data.",
        "function": "A function is a block of code which only runs when it is called. You can pass data, known as parameters, into a function.",
    }
    
    for key, value in python_docs.items():
        if key in query.lower():
            return value
    
    return "No specific information found for that query. Try asking about lists, dictionaries, sets, or functions."

# Example usage of the agent
def chat_with_coding_assistant():
    print("Python Coding Assistant (powered by your local LLM)")
    print("Type 'exit' to end the conversation\n")
    
    # Store conversation history for context (since ToolCallingAgent doesn't maintain state)
    conversation_history = []
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        # Add user input to conversation history
        conversation_history.append(f"User: {user_input}")
        
        # Create a new agent for each interaction
        coding_assistant = CodeAgent(
            name="PythonCodingAssistant",
            model=model,
            tools=[search_python_docs],
            additional_authorized_imports=[matplotlib.pyplot, numpy, pandas],  # Example of allowing additional imports
            
        )
        
        # Include conversation history in the prompt
        full_prompt = "\n".join(conversation_history) + "\n\nPlease respond to the latest message."
        
        response = coding_assistant.run(full_prompt)
        print(f"Assistant: {response}")
        
        # Add assistant response to conversation history
        conversation_history.append(f"Assistant: {response}")

if __name__ == "__main__":
    print("Reminder: Ensure LM Studio is running with a model loaded on http://127.0.0.1:1234\n")
    chat_with_coding_assistant() 