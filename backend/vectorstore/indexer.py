# backend/vectorstore/indexer.py

import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

VECTORSTORE_BASE_PATH = "vectorstore_index"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_vectorstore_path(session_id: str) -> str:
    # Each session gets its own FAISS index folder
    return f"{VECTORSTORE_BASE_PATH}_{session_id}"


def load_and_split_document(file_path: str):
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)


def index_document(file_path: str, session_id: str = "default"):
    chunks = load_and_split_document(file_path)
    embeddings = get_embeddings()
    path = get_vectorstore_path(session_id)

    # Create index for the new document
    new_index = FAISS.from_documents(chunks, embeddings)

    if os.path.exists(path):
        # Index already exists → merge new doc into existing index
        existing_index = FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        existing_index.merge_from(new_index)  # combines both indexes
        existing_index.save_local(path)
        print(f"✅ Merged {len(chunks)} chunks into existing index for session {session_id}")
    else:
        # First upload → create fresh index
        new_index.save_local(path)
        print(f"✅ Created new index with {len(chunks)} chunks for session {session_id}")

    return new_index


def load_vectorstore(session_id: str = "default"):
    embeddings = get_embeddings()
    path = get_vectorstore_path(session_id)
    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )


def vectorstore_exists(session_id: str = "default") -> bool:
    return os.path.exists(get_vectorstore_path(session_id))