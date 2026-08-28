import requests
import json
import sys

def test_lm_studio_connection():
    """
    Test if the connection to LM Studio's API is working properly.
    """
    print("Testing connection to LM Studio API...")
    
    # LM Studio API endpoint
    api_url = "http://127.0.0.1:1234/v1/chat/completions"
    
    # Simple test message
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, are you working?"}
        ],
        "temperature": 0.2,
        "max_tokens": 50
    }
    
    try:
        # Send a request to the API
        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=10
        )
        
        # Check if the request was successful
        if response.status_code == 200:
            result = response.json()
            assistant_message = result["choices"][0]["message"]["content"]
            print("\n✅ Connection successful!")
            print("\nLM Studio API response:")
            print(f"Assistant: {assistant_message}")
            return True
        else:
            print(f"\n❌ Error: Received status code {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Connection Error: Could not connect to LM Studio API.")
        print("Make sure LM Studio is running and the server is started.")
        print("Check that the server is running on http://localhost:1234")
        return False
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        return False

def print_instructions():
    """
    Print instructions for setting up LM Studio.
    """
    print("\n=== LM Studio Setup Instructions ===")
    print("1. Open LM Studio")
    print("2. Load a model (if not already loaded)")
    print("3. Go to the 'Local Server' tab")
    print("4. Click 'Start Server'")
    print("5. The server should be running at http://localhost:1234")
    print("6. Run this script again to test the connection")

if __name__ == "__main__":
    print("=== LM Studio Connection Test ===")
    
    success = test_lm_studio_connection()
    
    if not success:
        print_instructions()
        sys.exit(1)
    
    print("\nYou're all set! You can now run the example scripts:")
    print("- python local_llm_example.py")
    print("- python coding_assistant_agent.py")
    print("- python research_assistant_agent.py")
    sys.exit(0) 