# backend/main.py

import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load .env file first — so GROQ_API_KEY is available before anything else runs
load_dotenv()

from backend.vectorstore.indexer import index_document, vectorstore_exists
from backend.graph.orchestrator import orchestrator

app = FastAPI(title="SmartDoc AI Platform", version="1.0.0")

# CORS — allows frontend (Streamlit) to talk to this backend
# allow_origins=["*"] means any origin can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Folder where uploaded files are saved
UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)  # create folder if it doesn't exist

# Tracks the last uploaded file path (in memory — resets on server restart)
current_file_path: str = None


# Pydantic model — defines and validates the shape of incoming JSON request body
class QueryRequest(BaseModel):
    query: str
    agent: str = "rag"          # default to RAG if not specified
    session_id: str = "default" # default session if not specified


@app.get("/")
def root():
    return {"message": "SmartDoc AI Platform is running 🚀"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global current_file_path

    # Validate file type — only PDF and TXT allowed
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files supported"
        )

    # Save file to disk
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)  # streams file content to disk

    # Index the document into FAISS vectorstore
    current_file_path = file_path
    index_document(file_path)

    return {"message": f"✅ '{file.filename}' uploaded and indexed successfully!"}


@app.post("/query")
async def query_document(req: QueryRequest):
    # Guard: RAG needs vectorstore to exist
    if req.agent == "rag" and not vectorstore_exists():
        raise HTTPException(
            status_code=400,
            detail="No document uploaded yet. Please upload first."
        )

    # Guard: summary and action agents need the actual file
    if req.agent in ["summary", "action"] and not current_file_path:
        raise HTTPException(
            status_code=400,
            detail="No document uploaded yet. Please upload first."
        )

    # Build the state object for LangGraph
    # This is the dictionary that flows through the entire graph
    state = {
        "query": req.query,
        "agent": req.agent,
        "file_path": current_file_path or "",
        "session_id": req.session_id,
        "result": ""  # gets filled by whichever agent runs
    }

    # Pass state to orchestrator → routes to correct agent → returns updated state
    result = orchestrator.invoke(state)

    return {"agent": req.agent, "result": result["result"]}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "vectorstore_ready": vectorstore_exists(),
        "current_file": current_file_path
    }


### 🔁 Full picture — how a request flows end to end:
# POST /query
#     ↓
# main.py → builds state dict
#     ↓
# orchestrator.invoke(state)
#     ↓
# route_agent() → reads state["agent"] → picks node
#     ↓
# rag_node / summary_node / action_node / web_node
#     ↓
# calls the actual agent function
#     ↓
# agent fills state["result"]
#     ↓
# returns to main.py → sends back to user
