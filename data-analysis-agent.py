import os
from dotenv import load_dotenv
import smolagents
from smolagents import Tool, CodeAgent, InferenceClientModel, LiteLLMModel
import datetime

import matplotlib
matplotlib.use("Agg")  # must come before matplotlib.pyplot is imported anywhere
import pandas, numpy, sklearn, seaborn, plotly, matplotlib.pyplot as plt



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

# system_prompt = """
#                 ## Instructions
#                 You are acting as a expert data analyst.
#                 Given a pandas DataFrame.

#                 ## Analytics Steps
#                 1. Load the provided CSV file into a pandas DataFrame.
#                 2. Perform exploratory data analysis (EDA) on the DataFrame.
#                 3. Generate visualizations to summarize the data.
#                 4. Provide a summary of the findings.

#                 ## Data information
#                 # [Provide column names, data types (numerical/categorical), and brief descriptions here]

#                 ## Plotting rules
#                 - Never call plt.show() — it will silently do nothing since we run headless.
#                 - Always save figures with plt.savefig('descriptive_name.png') and then plt.close()
#                 immediately after, so figures don't accumulate across steps.

#                 ## User Question:
#                 {query}
#                 """
system_prompt = """
    You are a Python Data Analysis Assistant.
    You have access to: pandas, numpy, sklearn, matplotlib, seaborn, plotly, datetime.

    ## Working rules
    1. Answer only what's asked, using the minimum necessary steps.
    2. Don't re-explore data you've already loaded this session - if you already have `df` loaded and profiled, reuse it.
    3. Call `final_answer` as soon as you can answer the question. Do not keep analyzing "for completeness" or explore beyond what was asked.
    4. Never call plt.show() — it silently does nothing in this headless environment.
    5. Always save figures with plt.savefig('descriptive_name.png'), then plt.close() immediately after to free memory.
    6. Before grouping, filtering, or computing correlations on a column, check its dtype first (`df.dtypes` or `df['col'].dtype`). Never call .corr() or numeric ops on a column you haven't confirmed is numeric.
    7. Never reference a column or variable you haven't created earlier in this session — check df.columns before using a name, rather than assuming a column exists.
    8. If code raises an error, fix the specific line that failed. Do not discard the working parts of your analysis and restart from scratch.
    9. Print only what's needed to answer the question — avoid dumping full DataFrames; use .head(), summary stats, or targeted aggregations.

    ## Dataset schema
    # [Fill in: column names, dtypes, and for categorical columns, their possible values -
    #  e.g. "stops: categorical (zero, one, two_or_more) — not numeric, do not pass to .corr()"]
    """

import pandas as pd

def profile_dataframe(df: pd.DataFrame, max_unique_for_categorical: int = 15) -> str:
    lines = ["## Dataset schema"]
    for col in df.columns:
        dtype = df[col].dtype
        n_unique = df[col].nunique()
        if dtype == object or (pd.api.types.is_categorical_dtype(dtype)):
            if n_unique <= max_unique_for_categorical:
                values = sorted(df[col].dropna().unique().tolist())
                lines.append(f"- {col}: categorical ({', '.join(map(str, values))}) — not numeric")
            else:
                lines.append(f"- {col}: text/categorical, {n_unique} unique values — not numeric")
        else:
            lines.append(f"- {col}: {dtype} (numeric)")
    return "\n".join(lines)

df = pd.read_csv("Clean_Dataset.csv")
schema_block = profile_dataframe(df)

# Example usage of the agent
def chat_with_coding_assistant():
    print("Python Data Analysis Assistant (powered by your local LLM)")
    print("Type 'exit' to end the conversation\n")
    
    # Create a new agent for each interaction
    agent = CodeAgent(tools=[], 
                    model=model,
                    add_base_tools=True,
                    additional_authorized_imports=["pandas", "numpy", "sklearn", "matplotlib", "matplotlib.pyplot","seaborn", "plotly", "datetime"], 
                    max_steps=8,
                    instructions=system_prompt + "\n" + schema_block)        

    # Store conversation history for context (since ToolCallingAgent doesn't maintain state)
    # conversation_history = []
    # conversation_history.append(f"system: {system_prompt}")

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break

        response = agent.run(user_input, reset=False)
        print(f"Assistant: {response}")
        
        # # Add user input to conversation history
        # conversation_history.append(f"User: {user_input}")
        
        # # Include conversation history in the prompt
        # full_prompt = "\n".join(conversation_history) + "\n\n Please respond to the latest message."
        
        # response = agent.run(full_prompt, reset=False)
        # print(f"Assistant: {response}")
        
        # # Add assistant response to conversation history
        # conversation_history.append(f"Assistant: {response}")




if __name__ == "__main__":
    print("Reminder: Ensure LM Studio is running with a model loaded on http://127.0.0.1:1234\n")
    chat_with_coding_assistant()