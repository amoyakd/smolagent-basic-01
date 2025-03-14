import os
import requests
from typing import Optional
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

# Configure the model to use LM Studio's local API endpoint
model = OpenAIServerModel(
    model_id="local-model",  # This will use whatever model you have loaded in LM Studio
    api_base="http://localhost:1234/v1",  # Default LM Studio API endpoint
    api_key="not-needed",  # LM Studio doesn't require an API key by default
)

# Define a tool for web search (mock implementation)
@tool
def search_web(query: str) -> str:
    """
    Search the web for information.
    This is a mock implementation - in a real application, you would
    use a real search API like Google, Bing, or DuckDuckGo.
    
    Args:
        query: The search query
        
    Returns:
        str: Search results
    """
    # This is a simplified mock implementation
    # In a real application, you would use a real search API
    search_results = {
        "python programming": "Python is a high-level, interpreted programming language known for its readability and versatility. It's widely used in web development, data science, AI, and automation.",
        "machine learning": "Machine learning is a branch of artificial intelligence that focuses on building systems that learn from data. Popular ML libraries include TensorFlow, PyTorch, and scikit-learn.",
        "local llm": "Local LLMs (Large Language Models) are AI models that can be run on personal computers without requiring cloud services. Tools like LM Studio, Ollama, and LocalAI make it easier to run these models locally.",
        "smolagents": "smolagents is a Python library for creating AI agents with various LLM backends. It allows for creating autonomous agents that can use tools and perform tasks.",
        "python list": "In Python, a list is a collection of ordered and mutable items. You can define a list using square brackets []. For example: my_list = [1, 2, 3] or empty_list = []. Lists can contain items of different types and you can access elements by index: my_list[0].",
        "define a list": "In Python, you define a list using square brackets []. Examples: my_list = [1, 2, 3] (a list of integers), names = ['Alice', 'Bob', 'Charlie'] (a list of strings), mixed = [1, 'hello', 3.14] (a mixed-type list), or empty = [] (an empty list). You can access elements by index (starting from 0): my_list[0] returns the first element.",
        "list in python": "In Python, lists are ordered collections of items that can be of mixed types. You create lists using square brackets: my_list = [1, 2, 3]. Lists are mutable (can be changed after creation), support indexing (my_list[0]), slicing (my_list[1:3]), and have many built-in methods like append(), insert(), remove(), and sort()."
    }
    
    # Check for exact matches first
    if query.lower() in search_results:
        return search_results[query.lower()]
    
    # Check for partial matches
    for key, value in search_results.items():
        if key in query.lower():
            return value
    
    return "No specific information found for that query. Try a different search term."

# Define a tool for summarizing text
@tool
def summarize_text(text: str, max_length: Optional[int] = 100) -> str:
    """
    Summarize the given text.
    This uses the local LLM to generate a summary.
    
    Args:
        text: The text to summarize
        max_length: Maximum length of the summary in characters
        
    Returns:
        str: Summarized text
    """
    # In a real implementation, you might want to use a different agent or model for this
    # For simplicity, we'll just return a shortened version of the text
    if len(text) <= max_length:
        return text
    
    return text[:max_length] + "..."

# Example usage of the agent
def chat_with_research_assistant():
    print("Research Assistant (powered by your local LLM)")
    print("Type 'exit' to end the conversation\n")
    print("Example queries:")
    print("- 'What is Python programming?'")
    print("- 'Tell me about machine learning'")
    print("- 'Research local LLMs'")
    print("- 'What are smolagents?'")
    print("- 'How do I define a list in Python?'\n")
    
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
        research_assistant = ToolCallingAgent(
            name="ResearchAssistant",
            model=model,
            tools=[search_web, summarize_text],
        )
        
        # Include conversation history in the prompt
        full_prompt = "\n".join(conversation_history) + "\n\nPlease respond to the latest message."
        
        response = research_assistant.run(full_prompt)
        print(f"Assistant: {response}")
        
        # Add assistant response to conversation history
        conversation_history.append(f"Assistant: {response}")

if __name__ == "__main__":
    print("Reminder: Ensure LM Studio is running with a model loaded on http://localhost:1234\n")
    chat_with_research_assistant() 