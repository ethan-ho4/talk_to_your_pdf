import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint

# 1. Load the environment variable from your .env file
load_dotenv()
api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

def test_hf_connection():
    if not api_token:
        print("Error: HUGGINGFACEHUB_API_TOKEN not found in .env file.")
        return

    print(f"Checking connection for token starting with: {api_token[:5]}...")

    try:
        # 2. Initialize client directly to test raw connection
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=api_token)
        
        # 3. Try a simple prompt with a small model
        response = client.text_generation("What is the capital of France?", model="google/flan-t5-small", max_new_tokens=50)
        
        print("Success! API is working.")
        print(f"Model response: {response.strip()}")

    except Exception:
        import traceback
        traceback.print_exc()
        print("Failed to connect to Hugging Face.")

if __name__ == "__main__":
    test_hf_connection()