import os
import sys
from dotenv import load_dotenv

# Import our consolidated utilities
from util import (
    Model2VecEmbeddings, 
    load_and_split_pdf, 
    create_vector_store,
    load_vector_store, 
    get_llm, 
    get_rag_chain
)

def main():
    # 1. Setup
    load_dotenv()
    api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
    if not api_key:
        print("Error: HUGGINGFACEHUB_API_TOKEN or HF_TOKEN not found in environment.")
        return

    # 2. Get PDF Path
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = input("Enter the path to your PDF file: ").strip()
    
    if not os.path.exists(pdf_path):
        print(f"Error: File not found at {pdf_path}")
        return

    # 3. Build RAG Pipeline
    print("\n--- Building RAG Pipeline ---")
    try:
        # B. Initialize Models
        embedding_model = Model2VecEmbeddings()
        llm = get_llm(api_key)
        
        # C. Create/Load Store & Chain
        # Create a unique persistence directory based on the PDF filename
        pdf_name = os.path.basename(pdf_path)
        safe_name = "".join([c for c in pdf_name if c.isalnum() or c in (' ', '.', '_')]).strip()
        db_dir = os.path.join("db_data", safe_name)
        
        if os.path.exists(db_dir) and os.listdir(db_dir):
            vector_store = load_vector_store(embedding_model, db_dir)
        else:
            chunks = load_and_split_pdf(pdf_path)
            vector_store = create_vector_store(chunks, embedding_model, persist_directory=db_dir)
            
        rag_chain = get_rag_chain(vector_store, llm)
        
    except Exception as e:
        print(f"Failed to build pipeline: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n--- Ready to Chat! (Type 'quit' or 'exit' to stop) ---")
    
    # 4. Chat Loop
    while True:
        try:
            query = input("\nYou: ")
            if query.lower() in ["quit", "exit"]:
                break
            
            print("Thinking...")
            # The chain handles retrieval and generation automatically
            response = rag_chain.invoke({"question": query})
            
            print(f"Assistant: {response['answer']}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
