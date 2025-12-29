import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from util import SimpleRAG, load_and_split_pdf

# Mock for vector store
@pytest.fixture
def mock_vector_store():
    store = MagicMock()
    store.similarity_search.return_value = [
        Document(page_content="This is context 1."),
        Document(page_content="This is context 2."),
    ]
    return store

# Mock for LLM
@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="This is the answer.")
    return llm

def test_load_and_split_pdf(tmp_path):
    # Create a dummy PDF file (well, we can't easily make a valid PDF in a test without deps)
    # Instead, we'll mock PyPDFLoader
    with patch("util.PyPDFLoader") as MockLoader:
        mock_loader_instance = MockLoader.return_value
        mock_loader_instance.load.return_value = [Document(page_content="A " * 2000)]
        
        chunks = load_and_split_pdf("dummy.pdf")
        
        assert len(chunks) > 1 # Should split into multiple chunks
        assert MockLoader.called

def test_simple_rag_invoke(mock_vector_store, mock_llm):
    rag = SimpleRAG(mock_vector_store, mock_llm)
    
    response = rag.invoke({"question": "What is context?"})
    
    # Check that vector store was queried
    mock_vector_store.similarity_search.assert_called_with("What is context?", k=3)
    
    # Check that LLM was invoked
    mock_llm.invoke.assert_called_once()
    
    # Check response structure
    assert response["answer"] == "This is the answer."
    
def test_simple_rag_history(mock_vector_store, mock_llm):
    rag = SimpleRAG(mock_vector_store, mock_llm)
    
    # First turn
    rag.invoke({"question": "Q1"})
    assert len(rag.chat_history) == 2 # Q1 + A1
    
    # Second turn
    rag.invoke({"question": "Q2"})
    assert len(rag.chat_history) == 4 # Q1 + A1 + Q2 + A2
    
    # Check that history is passed to LLM on second turn
    args, _ = mock_llm.invoke.call_args
    passed_messages = args[0]
    # format: [System, Q1, A1, Q2]
    assert len(passed_messages) >= 4 
    assert isinstance(passed_messages[-1], HumanMessage)
    assert passed_messages[-1].content == "Q2"
