# Talk To Your PDF

A simple RAG (Retrieval-Augmented Generation) application that allows you to chat with your PDF documents using local embeddings and Hugging Face's LLM inference.

## Prerequisites

- Python 3.10+
- A Hugging Face API Token (for LLM inference)

## Installation

1. Clone the repository and navigate to the project directory.

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the root directory and add your Hugging Face token:
   ```
   HUGGINGFACEHUB_API_TOKEN=your_token_here
   ```

## Usage

Run the main script with your PDF file:

```bash
python main.py path/to/your/document.pdf
```

Example:
```bash
python main.py documents/report.pdf
```

1. The application will load the PDF and prepare the knowledge base.
   - **Note**: The vector store is saved to `db_data/`. Subsequent runs with the same file will be instant.
2. Once "Ready to Chat!" appears, type your questions effectively talking to your PDF.
3. Type `quit` or `exit` to end the session.

## Testing

This project includes a test suite using `pytest`. To run the tests:

```bash
pytest
```

## Architecture

- **Embeddings**: Uses `Model2Vec` (local, fast) via `model2vec`.
- **Vector Store**: `Chroma` (persistent). Stores index in `db_data/` derived from the PDF filename.
- **LLM**: `meta-llama/Llama-3.1-8B-Instruct` via Hugging Face API.
- **RAG Implementation**: Custom `SimpleRAG` class for robust retrieval and generation.
