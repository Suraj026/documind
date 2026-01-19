# DocuMind - RAG over Hugging Face Docs

This project builds a **Retrieval-Augmented Generation (RAG)** pipeline over Hugging Face documentation. It crawls documentation pages, safely processes **markdown + embedded code**, and stores structured chunks in a vector database for downstream retrieval and QA.

## System Workflow

![workflow](image.png)

---

## What Is Implemented

### 1. Async Documentation Crawler

- Recursively crawls Hugging Face docs starting from a seed URL
- Extracts rendered markdown content
- Output format:

```json
{
  "url": "markdown_content"
}
```

### 2. Crawl Persistence (Crash-Safe)

- Crawled output is stored in `crawl_output.json`
- On rerun:
  - If file exists → load from disk
  - Else → crawl and save
- Prevents data loss on system shutdown or embedding failures

### 3. Markdown-Aware Chunking

#### Step 1: Header-Based Splitting

- Uses `MarkdownHeaderTextSplitter`
- Preserves document structure:

```
  # Title
  ## Heading
  ### Sub-heading
```

#### Step 2: Content-Aware Recursive Splitting

**Code blocks**

- Detects fenced code blocks:

```python
from transformers import AutoModel
```

- Extracted separately
- Split using:

```python
  RecursiveCharacterTextSplitter.from_language(Language.PYTHON)
```

- Prevents breaking code semantics

**Text blocks**

- Remaining markdown text is split using:

```python
  RecursiveCharacterTextSplitter
```

### 4. Metadata-Enriched Documents

Each chunk is stored with metadata:

```json
{
  "url": "...",
  "Title": "...",
  "Heading": "...",
  "type": "text | python-code"
}
```

### 5. Embeddings

- Uses **Ollama** for local embeddings
- Model: `nomic-embed-text`

### 6. Vector Store

- Uses **Pinecone** (serverless)
- Stores dense vectors for semantic retrieval
- Designed to support hybrid retrieval later

---

## Project Structure

```
├── src/
│   ├── crawler.py           # Async recursive crawler
│   ├── vector_store.py      # Chunking, embedding, storage
├── .env                     # Pinecone API key (not tracked)
├── .env.example            # Environment template
├── .gitignore              # Git ignore file
├── requirements.txt        # Python dependencies
├── environment.yml         # Conda environment file
└── README.md               # Project documentation
```

---

## Setup Instructions

### Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai/) installed locally
- [Pinecone](https://www.pinecone.io/) account (free tier available)

### 1. Clone the Repository

```bash
git clone https://github.com/Suraj026/documind.git
cd documind
```

### 2. Set Up Python Environment

**Option A: Using Conda (Recommended)**

```bash
# Create environment from yml file
conda env create -f environment.yml

# Activate environment
conda activate documind
```

**Option B: Using venv**

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Install and Start Ollama

**Download Ollama:**

- Visit [https://ollama.ai/download](https://ollama.ai/download)
- Download and install for your OS

**Pull the embedding model:**

```bash
ollama pull nomic-embed-text
```

**Verify Ollama is running:**

```bash
ollama list
```

You should see `nomic-embed-text` in the list.

### 4. Set Up Pinecone

1. Create a free account at [https://www.pinecone.io/](https://www.pinecone.io/)
2. Create a new index:
   - Dimension: `768` (for nomic-embed-text)
   - Metric: `cosine`
   - Choose serverless (free tier)
3. Get your API key from the Pinecone dashboard

### 5. Configure Environment Variables

```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your Pinecone credentials
```

**.env file:**

```bash
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=your_index_name
```

---

## Running the Pipeline

### Basic Usage

```bash
python src/vector_store.py
```

This will:

1. Load cached crawl from `crawl_output.json` if available
2. Otherwise, crawl Hugging Face docs
3. Split markdown + code intelligently
4. Generate embeddings using Ollama
5. Store vectors in Pinecone

### Run Crawler Separately

```bash
python src/crawler.py
```

---

## Troubleshooting

### Ollama Connection Error

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# If not running, start Ollama
ollama serve
```

### Pinecone Authentication Error

- Verify your API key in `.env`
- Check index name matches your Pinecone dashboard
- Ensure index dimension is `768`

### Import Errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

---

## Current Status

Crawling  
Persistent storage  
Markdown + code-aware chunking  
Embedding  
Vector database ingestion

**Next Steps:**

- Retrieval implementation
- Streamlit UI for Q&A
- Hybrid search (dense + sparse)

---
