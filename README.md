# LangChain RAG Question-Answering System

**Author:** Palak Kothari

A Retrieval-Augmented Generation (RAG) pipeline built with LangChain for question-answering over a custom knowledge base of machine learning topics. This project demonstrates a complete RAG implementation with document loading, vector storage, retrieval, and generation capabilities.

## Features

- **Document Loading**: Automatic loading and processing of text documents
- **Vector Store**: FAISS-based vector storage for efficient similarity search
- **Embeddings**: OpenAI embeddings (text-embedding-3-small)
- **LLM Integration**: OpenAI GPT-3.5-turbo for generation
- **Conversation Memory**: Follow-up question support with conversation context
- **Source Citations**: Provides source document references for answers
- **Jupyter Notebook**: Interactive notebook interface (recommended for demos)
- **CLI Interface**: Fast command-line interface for queries
- **Web UI**: Streamlit-based web interface (nice-to-have)
- **Logging & Error Handling**: Comprehensive logging and error handling for debugging and monitoring

## Project Structure

```
assignmnet/
├── data/                    # Your .txt documents go here
├── src/                     # Source code modules
│   ├── document_loader.py   # Document loading and splitting
│   ├── embeddings.py        # Embedding model setup
│   ├── vector_store.py      # FAISS vector store management
│   ├── rag_pipeline.py      # Main RAG chain implementation
│   └── utils.py             # Utilities and logging
├── vectorstore/             # FAISS index storage (auto-generated)
├── logs/                    # Application logs (auto-generated)
├── cli.py                   # CLI interface
├── streamlit_app.py         # Streamlit web UI
├── rag_demo.ipynb          # Jupyter notebook demo
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Setup

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Installation

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   - Copy `.env.example` to `.env`
   - Add your OpenAI API key:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```

5. **Add your documents**:
   - Place your `.txt` files in the `data/` directory
   - The system will automatically load all `.txt` files from this directory

## Usage

### Jupyter Notebook (Recommended)

Open and run the interactive notebook:
```bash
jupyter notebook rag_demo.ipynb
# or
jupyter lab rag_demo.ipynb
```

The notebook provides:
- Step-by-step setup
- Example questions with outputs
- Follow-up question demonstrations
- Easy-to-modify cells for your own questions
- Visual output with formatted answers and sources

### CLI Interface (Primary)

**Interactive mode** (recommended):
```bash
python cli.py --model openai
```

**Single question**:
```bash
python cli.py --question "What is machine learning?" --model openai
```

**Rebuild the index**:
```bash
python cli.py --rebuild-index --model openai
```

**CLI Options**:
- `--question, -q`: Ask a single question (enters interactive mode if not provided)
- `--model, -m`: LLM provider (currently only `openai` supported, default: `openai`)
- `--rebuild-index`: Force rebuild of the vector store index
- `--data-dir`: Specify custom data directory (default: `data`)

**Follow-up Questions**: In interactive mode, the system maintains conversation context. You can ask follow-up questions like "Tell me more about that" or "What are the types?". Type `clear` to reset conversation memory.

### Streamlit Web UI (Nice-to-have)

Launch the web interface:
```bash
streamlit run streamlit_app.py
```

The UI will open in your browser at `http://localhost:8501`

Features:
- Interactive chat interface with conversation memory
- Follow-up question support
- Source document viewing
- Chat history
- Clear memory options

## Architecture

### Components

1. **Document Loader** (`src/document_loader.py`)
   - Loads all `.txt` files from the data directory
   - Splits documents into chunks (1000 chars, 200 overlap)
   - Preserves source metadata

2. **Embeddings** (`src/embeddings.py`)
   - Uses OpenAI `text-embedding-3-small`
   - Configurable via provider parameter

3. **Vector Store** (`src/vector_store.py`)
   - FAISS-based vector storage
   - Persistent index storage
   - Similarity search with configurable top-k

4. **RAG Pipeline** (`src/rag_pipeline.py`)
   - LangChain ConversationalRetrievalChain
   - Conversation memory for follow-up questions
   - Custom prompt template
   - Returns answers with source documents
   - Handles out-of-context questions gracefully

5. **Interfaces**
   - CLI: Fast, scriptable interface
   - Streamlit: User-friendly web UI

### Workflow

```
User Question
    ↓
RAG Pipeline (with Conversation Memory)
    ↓
Retriever (FAISS) → Top-k relevant chunks
    ↓
LLM (OpenAI GPT-3.5-turbo) → Generate answer from context + conversation history
    ↓
Update Conversation Memory
    ↓
Return Answer + Source Citations
```

## Configuration

### Chunking Parameters

Default values (can be modified in code):
- Chunk size: 1000 characters
- Chunk overlap: 200 characters

### Retrieval Parameters

- Top-k documents: 4 (configurable in `RAGPipeline.initialize()`)

### Model Selection

- **OpenAI**: `gpt-3.5-turbo` (LLM), `text-embedding-3-small` (embeddings)

## Logging & Error Handling

**Logging**:
- Logs are written to both console and `logs/app.log` file
- Structured logging with timestamps and log levels
- Comprehensive error logging with stack traces
- Logs initialization, queries, errors, and memory operations

**Error Handling**:
- Specific error types for configuration issues (API keys)
- User-friendly error messages in UI
- Graceful error handling with informative feedback
- Distinguishes between configuration errors and runtime errors

To adjust log level, modify `setup_logging()` in `src/utils.py`.

## Troubleshooting

**"API key not found" error**:
- Ensure `.env` file exists with correct API keys
- Check that keys are properly set (no extra spaces)

**"Data directory not found" error**:
- Ensure `data/` directory exists
- Place your `.txt` files in the `data/` directory

**Index loading errors**:
- Try rebuilding the index with `--rebuild-index` flag
- Delete `vectorstore/` directory and rebuild

**Import errors**:
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ required)

**Follow-up questions not working**:
- Conversation memory is session-based (CLI) or app-based (Streamlit)
- Use `clear` command in CLI or "Clear Memory" button in Streamlit to reset
- Memory persists within the same session

## Future Improvements

See `APPROACH.md` for detailed discussion of approach, trade-offs, and future improvements.

## Author

**Palak Kothari**

This project was developed as part of an assignment to demonstrate proficiency with LangChain, RAG pipelines, and modern LLM tooling.

## License

This project is for evaluation purposes only.

