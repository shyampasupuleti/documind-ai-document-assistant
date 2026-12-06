# DocuMind – AI-Powered Document Assistant

DocuMind is an AI-powered document assistant that allows users to upload multiple PDF documents, ask questions in natural language, and receive context-aware answers grounded in the uploaded content.

Built using Retrieval-Augmented Generation (RAG), FAISS, and Large Language Models (LLMs), DocuMind helps users search and understand documents with page-level source references.

## Key Features

- **Multi-PDF Upload:** Upload and manage multiple PDF documents.
- **Retrieval-Augmented Generation (RAG):** Retrieve relevant document content to generate context-grounded answers.
- **Multi-Document Search:** Ask questions across multiple uploaded documents.
- **Page-Level Citations:** Identify the source document and page associated with retrieved information.
- **OCR Support:** Extract text from scanned PDFs using Optical Character Recognition.
- **Vector Search:** Use FAISS for efficient similarity-based retrieval.
- **Persistent Storage:** Store document metadata and chat history using SQLite.
- **Multiple AI Providers:** Support for Ollama and Google Gemini.
- **Document Management:** Manage uploaded documents and their associated indexes.

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| LLM Integration | Ollama, Google Gemini |
| RAG Framework | Custom RAG Pipeline |
| Vector Database | FAISS |
| Embeddings | Sentence Transformers |
| Database | SQLite |
| PDF Processing | PyMuPDF |
| OCR | Tesseract |

## Architecture

```text
                 ┌──────────────────────┐
                 │      Streamlit       │
                 │      User Interface  │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │    Document Manager  │
                 │ Upload and Processing│
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │   PDF Text Extraction│
                 │     OCR Processing   │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │   Text Chunking      │
                 │   Embedding Creation │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │     FAISS Index      │
                 │   Vector Retrieval   │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │    RAG Pipeline      │
                 │ Context Construction│
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │   Ollama / Gemini   │
                 │   Answer Generation │
                 └──────────┬───────────┘
                            │
                 ┌──────────▼───────────┐
                 │ Answer with Sources │
                 └──────────────────────┘
```

## Project Structure

```text
AI-Document-Assistant/
│
├── app.py
├── ai_provider.py
├── database.py
├── document_manager.py
├── ocr_processor.py
├── rag_pipeline.py
├── create_scanned_pdf.py
├── test_retrieval.py
├── requirements.txt
├── .gitignore
│
└── data/                  # Local application data
    ├── documents/
    ├── indexes/
    └── app.db
```

The `data/` directory is generated locally and is excluded from Git.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/shyampasupuleti/documind-ai-document-assistant.git

cd documind-ai-document-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the AI provider

DocuMind supports Ollama and Google Gemini.

**Option A: Ollama (Local LLM)**

Install Ollama and download a supported model:

```bash
ollama pull llama3.1:8b
```

Start the Ollama service and configure the application to use it.

Example configuration:

```env
AI_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434
```

**Option B: Google Gemini**

Create a Google Gemini API key and configure it through your local environment:

```env
AI_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Keep API keys private. Never commit `.env` or other secret files.

Use the environment variable names expected by your application's current configuration.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Usage

1. Launch DocuMind.
2. Upload one or more PDF documents.
3. Allow the application to process and index the documents.
4. Ask questions in natural language.
5. Review generated answers and page-level source references.
6. Continue conversations using the available chat functionality.

## Testing

Run the retrieval test script:

```bash
python test_retrieval.py
```

## Future Improvements

- Cloud deployment and scalable document storage.
- Improved retrieval ranking and hybrid search.
- Support for additional document formats.
- More advanced document analytics.
- Enhanced evaluation of answer accuracy and source relevance.

## Author

**Shyam Kumar Pasupuleti**

GitHub: [@shyampasupuleti](https://github.com/shyampasupuleti)

## License

This project is currently published without a specified open-source license. All rights are reserved unless a license is added.