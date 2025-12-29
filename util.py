import os
from typing import List
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from model2vec import StaticModel

# ==============================================================================
# EMBEDDINGS WRAPPER
# ==============================================================================
class Model2VecEmbeddings(Embeddings):
    def __init__(self, model_name: str = "mikeee/m2v-gemma-embedding-300m"):
        print(f"Loading Model2Vec model: {model_name}")
        self.model = StaticModel.from_pretrained(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode([text])[0]
        return embedding.tolist()

# ==============================================================================
# PDF & DATA LOADING
# ==============================================================================
def load_and_split_pdf(pdf_path: str):
    """Loads a PDF and splits it into chunks."""
    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split PDF into {len(chunks)} text chunks.")
    return chunks

def create_vector_store(chunks, embedding_model, persist_directory=None):
    """Creates a Chroma vector store from chunks."""
    print(f"Creating Vector Store (Persist: {persist_directory})...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="pdf_collection",
        persist_directory=persist_directory
    )
    return vector_store

def load_vector_store(embedding_model, persist_directory):
    """Loads an existing Chroma vector store."""
    print(f"Loading existing Vector Store from {persist_directory}...")
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_name="pdf_collection"
    )
    return vector_store

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# ==============================================================================
# MODEL & CHAIN SETUP
# ==============================================================================
def get_llm(api_key: str):
    """Initialize the ChatOpenAI client pointing to Hugging Face."""
    return ChatOpenAI(
        model="meta-llama/Llama-3.1-8B-Instruct",
        openai_api_key=api_key,
        openai_api_base="https://router.huggingface.co/v1",
        temperature=0.1
    )

class SimpleRAG:
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.chat_history = []

    def invoke(self, inputs: dict):
        query = inputs["question"]
        
        # 1. Retrieve relevant docs
        docs = self.vector_store.similarity_search(query, k=3)
        context_text = "\n\n".join([d.page_content for d in docs])
        
        # 2. Construct Prompt
        system_prompt = f"""You are a helpful assistant. Use the following pieces of context to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context_text}
"""
        messages = [
            SystemMessage(content=system_prompt),
        ]
        # Add history (simplified)
        for msg in self.chat_history:
            messages.append(msg)
            
        messages.append(HumanMessage(content=query))
        
        # 3. Generate
        response_msg = self.llm.invoke(messages)
        answer = response_msg.content
        
        # 4. Update History
        self.chat_history.append(HumanMessage(content=query))
        self.chat_history.append(response_msg)
        
        return {"answer": answer}

def get_rag_chain(vector_store, llm):
    """Creates a SimpleRAG chain."""
    return SimpleRAG(vector_store, llm)
