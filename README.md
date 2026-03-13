# 🧠 SmartDoc AI Platform

> A multi-agent document intelligence platform built with LangChain, LangGraph, and Groq. Upload PDFs or TXT files and interact with them through four specialized AI agents.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135-green)
![LangChain](https://img.shields.io/badge/LangChain-1.2-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-latest-purple)
![Groq](https://img.shields.io/badge/LLM-Groq-red)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-ff4b4b)

---

## 📌 Project Overview

SmartDoc AI is a portfolio project demonstrating a production-grade GenAI platform. Users upload documents and interact with them through four specialized agents orchestrated by a LangGraph state graph.

```
[User uploads PDF/TXT]
        ↓
[FastAPI Backend]
        ↓
[LangGraph Orchestrator] ← routes based on agent type
        ↓
   ┌────┴─────┬──────────┬───────────┐
[RAG Agent] [Summary] [Action]  [Web Search]
        ↓
[FAISS Vector Store] ← retrieves context
        ↓
[Groq LLM] ← generates response
        ↓
[Streamlit UI] ← displays result
```

---

## 🤖 Agents

| Agent | Description | Chain Type | Uses Memory |
|---|---|---|---|
| **RAG** | Answers questions from uploaded documents | LCEL + FAISS retriever | ✅ Yes |
| **Summary** | Generates structured document summaries | Custom map_reduce | ❌ No |
| **Action** | Extracts action items, tasks, and todos | Custom prompt template | ❌ No |
| **Web** | Searches the internet for real-time info | ReAct loop (LangGraph) | ❌ No |

---

## 🏗️ Architecture

### Tech Stack

| Layer | Local (Phase 1) | AWS (Phase 2) |
|---|---|---|
| **LLM** | Groq (`llama-3.3-70b-versatile`) | Amazon Bedrock |
| **Tool-Use LLM** | Groq (`moonshotai/kimi-k2-instruct`) | Amazon Bedrock |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` (local) | Titan Embeddings |
| **Vector Store** | FAISS (local) | S3 Vector Store |
| **Memory** | In-memory (`ChatMessageHistory`) | DynamoDB |
| **Backend** | FastAPI | Lambda + API Gateway |
| **Frontend** | Streamlit | Streamlit / Amplify |
| **Storage** | Local filesystem | S3 |

### Folder Structure

```
smartdoc-ai/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app — /upload, /query, /health
│   ├── agents/
│   │   ├── rag_agent.py         # LCEL RAG chain with memory
│   │   ├── summary_agent.py     # Custom map_reduce summarization
│   │   ├── action_agent.py      # Prompt template → action extraction
│   │   └── web_agent.py         # ReAct agent with DuckDuckGo
│   ├── graph/
│   │   └── orchestrator.py      # LangGraph StateGraph — routes to agents
│   ├── memory/
│   │   └── store.py             # ChatMessageHistory per session
│   └── vectorstore/
│       └── indexer.py           # FAISS indexing + multi-doc merge
├── frontend/
│   └── app.py                   # Streamlit UI
├── aws/
│   └── lambda_handler.py        # AWS Lambda entry point (Phase 2)
├── requirements.txt
├── test_install.py
└── .env                         # API keys (gitignored)
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.11+
- Git Bash (Windows) or Terminal (Mac/Linux)
- [Groq API key](https://console.groq.com) (free tier)

### 1. Clone the repository

```bash
git clone https://github.com/sachi7479/smartdoc-ai.git
cd smartdoc-ai
```

### 2. Create virtual environment

```bash
# Windows
py -3.11 -m venv venv
source venv/Scripts/activate

# Mac/Linux
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TOOL_MODEL=moonshotai/kimi-k2-instruct
```

### 5. Verify installation

```bash
python test_install.py
```

---

## 🚀 Running the Application

### Start the backend (Terminal 1)

```bash
uvicorn backend.main:app --reload --port 8000
```

Backend runs at: `http://localhost:8000`
Swagger UI: `http://localhost:8000/docs`

### Start the frontend (Terminal 2)

```bash
streamlit run frontend/app.py
```

Frontend runs at: `http://localhost:8501`

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/health` | Returns server status and active sessions |
| `POST` | `/upload?session_id=xxx` | Upload and index a PDF or TXT file |
| `POST` | `/query` | Query using any of the 4 agents |

### Example `/query` request

```json
{
  "query": "What are the main topics in this document?",
  "agent": "rag",
  "session_id": "your-session-id"
}
```

### Supported agents

```
"rag"     → Q&A on uploaded document
"summary" → Full document summary
"action"  → Extract action items
"web"     → Live web search
```

---

## 🧠 Key Technical Decisions

### Why LangGraph over plain LangChain?
LangChain chains are linear — they can't branch or route conditionally. LangGraph allows building a **graph** where the orchestrator decides which agent to invoke based on the request type. This enables clean multi-agent routing without if/else spaghetti code.

### Why FAISS over a hosted vector DB?
FAISS runs entirely locally with no API costs — ideal for Phase 1 development. Each user session gets its own FAISS index, and multiple documents are merged using `FAISS.merge_from()` so users can query across all uploaded files simultaneously.

### Why Groq over OpenAI?
Groq's free tier provides generous rate limits with very fast inference speeds (`llama-3.3-70b-versatile`). For tool-use (ReAct web agent), `moonshotai/kimi-k2-instruct` was selected after testing available Groq models for reliable function calling.

### Memory Architecture
`ChatMessageHistory` from `langchain_community` stores conversation history per `session_id` in RAM. This is intentionally simple for Phase 1 and will be replaced with DynamoDB in Phase 2 for persistence across server restarts.

### Multi-document Support
Each upload merges into the session's existing FAISS index rather than replacing it. This allows users to upload multiple documents and query across all of them in a single conversation.

---

## 🗺️ Roadmap

### Phase 1 — Local ✅
- [x] FastAPI backend with document upload
- [x] FAISS vector store with session-based indexing
- [x] RAG Agent (LCEL chain + memory)
- [x] Summary Agent (custom map_reduce)
- [x] Action Agent (custom prompt template)
- [x] Web Agent (ReAct loop + DuckDuckGo)
- [x] LangGraph orchestrator
- [x] Streamlit frontend
- [x] Multi-document support per session

### Phase 2 — AWS 🔜
- [ ] Swap FAISS → S3 Vector Store
- [ ] Swap in-memory → DynamoDB
- [ ] Deploy backend → AWS Lambda + API Gateway
- [ ] Connect AWS Bedrock (Claude / Nova)
- [ ] Deploy frontend → Streamlit Cloud / Amplify
- [ ] Per-session file management with S3

---

## 🐛 Known Issues & Limitations

- **Memory resets on server restart** — `ChatMessageHistory` is RAM-based. Phase 2 fixes this with DynamoDB.
- **Single file per summary/action** — Summary and Action agents process the most recently uploaded file. A future improvement would allow selecting which document to summarize.
- **Groq model deprecations** — Groq frequently deprecates models. If a model error occurs, run the model list check below and update `.env`.

```bash
python -c "
from groq import Groq; import os; from dotenv import load_dotenv
load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))
[print(m.id) for m in client.models.list().data]
"
```

---

## 📦 Dependencies

```
langchain==1.2.x
langchain-community
langchain-groq
langchain-text-splitters
langgraph
fastapi
uvicorn
streamlit
faiss-cpu
sentence-transformers
pypdf
python-dotenv
duckduckgo-search
ddgs
boto3                    # Phase 2
langchain-aws            # Phase 2
```

---

## 👤 Author

**Sachin** — [github.com/sachi7479](https://github.com/sachi7479)

---

## 📄 License

This project is for portfolio and educational purposes.