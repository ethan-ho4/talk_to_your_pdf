import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from rag_pipeline import Model2VecEmbeddings # Using our custom LangChain embedding class

class UnifiedModelWrapper:
    """
    A single wrapper that can handle BOTH:
    1. Chat Generation (LLM)
    2. Text Embeddings
    
    It 'switches' modes based on the model_type argument.
    """
    def __init__(self, model_name: str, model_type: str, api_key: Optional[str] = None):
        self.model_type = model_type
        self.model_name = model_name
        
        print(f"Initializing Wrapper for [{model_type.upper()}] using model: {model_name}")
        
        if self.model_type == "chat":
            # Initialize LangChain Chat Model
            # We use ChatOpenAI because it matches the Hugging Face Router API format
            self.client = ChatOpenAI(
                model=model_name,
                openai_api_key=api_key,
                openai_api_base="https://router.huggingface.co/v1"
            )
            
        elif self.model_type == "embedding":
            # Initialize LangChain Embedding Model
            self.client = Model2VecEmbeddings(model_name=model_name)
            
        else:
            raise ValueError("model_type must be 'chat' or 'embedding'")

    def invoke(self, input_data: Any):
        """
        Universal call method.
        - If Chat: input_data should be a prompt string.
        - If Embedding: input_data should be a text string or list of strings.
        """
        if self.model_type == "chat":
            return self._run_chat(input_data)
        elif self.model_type == "embedding":
            return self._run_embedding(input_data)

    def _run_chat(self, prompt: str):
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=prompt)
        ]
        response = self.client.invoke(messages)
        return response.content

    def _run_embedding(self, text: Any):
        # LangChain embeddings usually have separate methods for docs vs query
        # We'll default to embed_query for single strings
        if isinstance(text, list):
            return self.client.embed_documents(text)
        else:
            return self.client.embed_query(text)

# ==========================================
# TEST BLOCK
# ==========================================
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
    
    # 1. Test Chat Mode
    print("\n--- Testing CHAT Mode ---")
    chat_wrapper = UnifiedModelWrapper(
        model_name="meta-llama/Llama-3.1-8B-Instruct",
        model_type="chat",
        api_key=api_key
    )
    answer = chat_wrapper.invoke("What is 2 + 2?")
    print(f"Chat Answer: {answer}")

    # 2. Test Embedding Mode
    print("\n--- Testing EMBEDDING Mode ---")
    embed_wrapper = UnifiedModelWrapper(
        model_name="mikeee/m2v-gemma-embedding-300m",
        model_type="embedding"
    )
    vector = embed_wrapper.invoke("Hello World")
    print(f"Embedding Vector (First 5): {vector[:5]}...")
