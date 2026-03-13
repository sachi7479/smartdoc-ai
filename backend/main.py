# backend/main.py

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from backend.vectorstore.indexer import index_document, vectorstore_exists
from backend.graph.orchestrator import orchestrator

app = FastAPI(title="SmartDoc AI Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Dictionary: session_id → file_path (replaces single global variable)
session_file_store: dict[str, str] = {}


class QueryRequest(BaseModel):
    query: str
    agent: str = "rag"
    session_id: str = "default"


@app.get("/")
def root():
    return {"message": "SmartDoc AI Platform is running 🚀"}


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    session_id: str = "default"   # accept session_id as query param
):
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files supported")

    # Save file with session_id prefix to avoid collisions between sessions
    file_path = os.path.join(UPLOAD_DIR, f"{session_id}_{file.filename}")
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Store file path per session
    session_file_store[session_id] = file_path

    # Index with session_id so each session has its own FAISS index
    index_document(file_path, session_id)

    return {"message": f"✅ '{file.filename}' uploaded and indexed successfully!"}


@app.post("/query")
async def query_document(req: QueryRequest):
    if req.agent == "rag" and not vectorstore_exists(req.session_id):
        raise HTTPException(status_code=400, detail="No document uploaded yet.")

    if req.agent in ["summary", "action"] and req.session_id not in session_file_store:
        raise HTTPException(status_code=400, detail="No document uploaded yet.")

    state = {
        "query": req.query,
        "agent": req.agent,
        "file_path": session_file_store.get(req.session_id, ""),
        "session_id": req.session_id,
        "result": ""
    }

    result = orchestrator.invoke(state)
    return {"agent": req.agent, "result": result["result"]}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "active_sessions": len(session_file_store)
    }