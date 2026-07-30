"""
ingest.py
---------
Step 1 of RAG: load your documents, split them into small chunks,
convert each chunk into a vector embedding, and store those vectors
in a local Chroma database so we can search them later.

Embeddings run on a free, local, open-source model (no API key or
billing needed for this step) - only the chat.py answer-generation
step requires a paid API key.

Run this once (or whenever your source documents change):
    python ingest.py

First run will download the embedding model (~90MB) from Hugging Face -
this happens once and is cached locally after that.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()  # reads your API key from a local .env file

DOCS_DIR = "sample_docs"
PERSIST_DIR = "chroma_db"  # where the vector database is saved on disk


def load_documents():
    """Load every .txt file in sample_docs/ into LangChain Document objects."""
    docs = []
    for filename in os.listdir(DOCS_DIR):
        if filename.endswith(".txt"):
            path = os.path.join(DOCS_DIR, filename)
            loader = TextLoader(path)
            docs.extend(loader.load())
    return docs


def chunk_documents(docs):
    """
    Split long documents into overlapping chunks.
    Why chunk? Embedding models and LLM context windows work better with
    small, focused pieces of text rather than one giant document.
    Overlap helps avoid cutting a sentence's meaning in half at a chunk boundary.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # ~500 characters per chunk
        chunk_overlap=75,    # chunks overlap by 75 characters so context isn't lost
    )
    return splitter.split_documents(docs)


def build_vector_store(chunks):
    """
    Turn each chunk into a vector embedding and store it in Chroma.
    Chroma saves this to disk in PERSIST_DIR, so you don't need to
    re-embed every time you run a query.

    Uses all-MiniLM-L6-v2, a small, fast, free embedding model that
    runs locally on your CPU - no API key or internet cost involved.
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vector_store


if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents()
    print(f"  Loaded {len(docs)} document(s)")

    print("Splitting into chunks...")
    chunks = chunk_documents(docs)
    print(f"  Created {len(chunks)} chunks")

    print("Embedding and storing in Chroma...")
    build_vector_store(chunks)
    print(f"Done. Vector store saved to ./{PERSIST_DIR}")
