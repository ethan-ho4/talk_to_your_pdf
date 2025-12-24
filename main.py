import os
from dotenv import load_dotenv
from openai import OpenAI

def main():
    # Load environment variables
    load_dotenv()
    
    # Get the token
    # Trying HUGGINGFACEHUB_API_TOKEN first, as used in other files
    api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    
    # Fallback or check if user intended HF_TOKEN
    if not api_key:
        api_key = os.getenv("HF_TOKEN")
        
    if not api_key:
        print("Error: Could not find HUGGINGFACEHUB_API_TOKEN or HF_TOKEN in environment.")
        return

    print(f"Using API Token starting with: {api_key[:5]}...")

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=api_key,
    )

    try:
        print("Sending request to Hugging Face router...")
        completion = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": "What is the capital of France?"
                }
            ],
            max_tokens=500,
        )
        print("Response received:")
        print(completion.choices[0].message.content)
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()