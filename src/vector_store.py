import os
import re
import asyncio
import json
import hashlib
from typing import List, Dict
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter, Language
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder
from dotenv import load_dotenv
from crawler import recursive_crawl

load_dotenv()

# 1. LOAD MODELS AND SETUP
### Load embeddding model for sparse vector
embeddings = OllamaEmbeddings(
    model = 'nomic-embed-text:latest'
)

### Load sparse encoder
sparseEncoder = BM25Encoder().default()

### Pinecone DB setup
indexName = "huggingface-rag"
pc = Pinecone(api_key = os.getenv("PINECONE_API_KEY"))

# Create index
if indexName not in pc.list_indexes().names():
    pc.create_index(
        name = indexName,
        dimension = 768,
        metric = "dotproduct", # for sparse search
        spec = ServerlessSpec(
            cloud = "aws",
            region = "us-east-1"
        )
    )

index = pc.Index(indexName)
vectorStore = PineconeVectorStore(embedding = embeddings, index = index)

# 2. CREATE SPLITTERS
### Create splitters
headersToSplit = [
    ("#", "Title"),
    ("##", "Heading"),
    ("###", "Sub-Heading"),
]
markdownSplitter = MarkdownHeaderTextSplitter(headersToSplit)
recursiveSplitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50,
)

### Detect code blocks
codeDetect = re.compile(r"```\n(.*?)\n```", re.DOTALL)

### Helper function
def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

### Extract code blocks
def extract_code_blocks(text: str) -> List[str]:
    return [match.group(1) for match in codeDetect.finditer(text)]

### Extract text bocks
def remove_code_blocks(text: str) -> str:
    return codeDetect.sub("", text)

### Split code blocks
def split_code(code: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=600,
        chunk_overlap=80
    )
    return splitter.split_text(code)

### Split markdown blocks
def split_markdown(markdown : str, metadata : dict) -> List[Document]:
    docs = []
    codeText = extract_code_blocks(markdown) # Store code blocks
    for code in codeText:
        for chunk in split_code(code):  # Recursively split extracted code blocks
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={**metadata, "type" : "python-code"} 
                )
            )
    
    markdownText = remove_code_blocks(markdown) # Store markdown texts
    # for text in markdownText:
    for chunk in recursiveSplitter.split_text(markdownText):   # Recursively split extracted markdown docs
        docs.append(
            Document(
                page_content=chunk,
                metadata={**metadata, "type" : "text"}
            )
        )
    return docs

# 3. DATA INGESTION
def data_ingestion(data : Dict[str, str]) -> None:
    vector = []
    all_texts = []

    # Collect texts 
    for url, markdown in data.items():
        ### Recursively split into markdown docs
        markdownSplit = markdownSplitter.split_text(markdown)
        for document in markdownSplit:
            metadata = {
                "url" : url,
                **document.metadata
            }
            ### Split code and markdown blocks
            block = split_markdown(document.page_content, metadata)
            for doc in block:
                if doc.page_content.strip():
                    all_texts.append(doc.page_content)

    # Fit in corpus
    sparseEncoder.fit(all_texts)

    # Encode and upsert
    for url, markdown in data.items():
        markdownSplit = markdownSplitter.split_text(markdown)
        for document in markdownSplit:
            metadata = {
                "url": url,
                **document.metadata
            }
            block = split_markdown(document.page_content, metadata)
            for doc in block:
                if not doc.page_content.strip():
                    continue

                denseVector = embeddings.embed_query(doc.page_content)
                sparseVector = sparseEncoder.encode_documents(doc.page_content)

                vector.append({
                    "id": f"{url}-{stable_id(doc.page_content)}",
                    "values": denseVector,
                    "sparse_values": sparseVector,
                    "metadata": {
                        **doc.metadata,
                        "text": doc.page_content
                    }
                })
    if vector:
        index.upsert(vector)
        print("Data ingestion complete !")
    else:
        print("ERROR : No ingestion")
    

###########################################
CRAWL_CACHE_PATH = "crawl_output.json"
async def load_or_crawl(urls: List[str]) -> Dict[str, str]:
    if os.path.exists(CRAWL_CACHE_PATH):
        print("Loading crawled data from disk...")
        with open(CRAWL_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    print("No cache found. Crawling website...")
    
    # Await the async crawl
    pages = await recursive_crawl(urls)

    # Save to disk
    with open(CRAWL_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"Saved crawl output to {CRAWL_CACHE_PATH}")
    return pages
#####################################################

# 4. STORE
async def main():
    urls = ["https://huggingface.co/docs"]
    
    # ✅ Await the async load/crawl
    pages = await load_or_crawl(urls)
    
    # Ingest into Pinecone
    data_ingestion(pages)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
