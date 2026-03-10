# backend/vectorstore/indexer.py

import os
from pathlib import Path

# LangChain document loaders — know how to read PDF and TXT files
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# Splits large documents into smaller overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# HuggingFace embeddings — converts text to numbers (vectors), runs locally, FREE
from langchain_community.embeddings import HuggingFaceEmbeddings

# FAISS — Facebook's library for fast similarity search on vectors
from langchain_community.vectorstores import FAISS

# Where we save the FAISS index on disk
VECTORSTORE_PATH = "vectorstore_index"


def get_embeddings():
    # This model runs 100% locally — no API key needed
    # "all-MiniLM-L6-v2" is small, fast, and good enough for most tasks
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def load_and_split_document(file_path: str):
    ext = Path(file_path).suffix.lower()  # get file extension → .pdf or .txt

    # Choose the right loader based on file type
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    documents = loader.load()  # loads raw text from the file

    # Split into chunks of 500 chars, with 50 char overlap between chunks
    # Overlap ensures we don't lose context at chunk boundaries
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(documents)


def index_document(file_path: str):
    # Step 1: Load and split the document into chunks
    chunks = load_and_split_document(file_path)

    # Step 2: Get the embedding model
    embeddings = get_embeddings()

    # Step 3: Convert chunks → embeddings → store in FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Step 4: Save to disk so we can reload it later
    vectorstore.save_local(VECTORSTORE_PATH)

    print(f"✅ Indexed {len(chunks)} chunks from {file_path}")
    return vectorstore


def load_vectorstore():
    # Load the previously saved FAISS index from disk
    embeddings = get_embeddings()
    return FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True  # required flag for loading local FAISS
    )


def vectorstore_exists() -> bool:
    # Simple check — has any document been indexed yet?
    return os.path.exists(VECTORSTORE_PATH)