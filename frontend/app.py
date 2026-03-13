# frontend/app.py

import streamlit as st
import requests
import uuid

BACKEND_URL = "http://localhost:8000"

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="🧠",
    layout="wide"
)

# ─────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_uploaded" not in st.session_state:
    st.session_state.file_uploaded = False

if "uploaded_files_list" not in st.session_state:
    # List of all uploaded filenames for this session
    st.session_state.uploaded_files_list = []

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.title("🧠 SmartDoc AI")
    st.markdown("*Multi-Agent Document Intelligence*")
    st.divider()

    st.subheader("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or TXT file",
        type=["pdf", "txt"],
        help="Upload a document to analyze"
    )

    # Only process if file is new (not already in our list)
    if uploaded_file and uploaded_file.name not in st.session_state.uploaded_files_list:

        # Add to list FIRST to prevent re-triggering on every Streamlit rerun
        st.session_state.uploaded_files_list.append(uploaded_file.name)

        with st.spinner(f"Indexing '{uploaded_file.name}'..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    files=files,
                    params={"session_id": st.session_state.session_id},
                    timeout=120
                )

                if response.status_code == 200:
                    # Mark that at least one file is uploaded
                    st.session_state.file_uploaded = True
                    st.success(f"✅ '{uploaded_file.name}' indexed!")
                else:
                    # Upload failed — remove from list so user can retry
                    st.session_state.uploaded_files_list.remove(uploaded_file.name)
                    st.error(f"❌ Upload failed: {response.json()['detail']}")

            except Exception as e:
                # Upload failed — remove from list so user can retry
                st.session_state.uploaded_files_list.remove(uploaded_file.name)
                st.error(f"❌ Error: {str(e)}")

    st.divider()

    st.subheader("🤖 Select Agent")
    agent = st.selectbox(
        "Choose an agent",
        options=["rag", "summary", "action", "web"],
        format_func=lambda x: {
            "rag": "🔍 RAG — Ask questions about document",
            "summary": "📝 Summary — Summarize document",
            "action": "✅ Action — Extract action items",
            "web": "🌐 Web — Search the internet"
        }[x]
    )

    st.divider()

    # Show ALL uploaded documents for this session
    st.subheader("📊 Uploaded Documents")
    if st.session_state.uploaded_files_list:
        for fname in st.session_state.uploaded_files_list:
            st.success(f"📄 {fname}")
    else:
        st.warning("No documents uploaded")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ─────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────
st.title("🧠 SmartDoc AI Platform")
st.caption("Multi-agent document intelligence powered by LangChain + LangGraph + Groq")
st.divider()

# Render all previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ─────────────────────────────────────────
# CHAT INPUT
# ─────────────────────────────────────────
if agent in ["summary", "action"]:
    button_label = {
        "summary": "📝 Generate Summary",
        "action": "✅ Extract Action Items"
    }[agent]

    if st.button(button_label, type="primary"):
        if not st.session_state.file_uploaded:
            st.error("Please upload a document first!")
        else:
            trigger_msg = f"Generate {agent} for uploaded document"
            st.session_state.messages.append({
                "role": "user",
                "content": trigger_msg
            })

            with st.spinner(f"Running {agent} agent..."):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/query",
                        json={
                            "query": trigger_msg,
                            "agent": agent,
                            "session_id": st.session_state.session_id
                        },
                        timeout=120
                    )

                    if response.status_code == 200:
                        result = response.json()["result"]
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result
                        })
                    else:
                        st.error(f"❌ Error: {response.json()['detail']}")

                except Exception as e:
                    st.error(f"❌ Error connecting to backend: {str(e)}")

            st.rerun()

else:
    placeholder = {
        "rag": "Ask a question about your document...",
        "web": "Search the web for anything..."
    }[agent]

    if query := st.chat_input(placeholder):
        if agent == "rag" and not st.session_state.file_uploaded:
            st.error("Please upload a document first!")
        else:
            st.session_state.messages.append({
                "role": "user",
                "content": query
            })

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = requests.post(
                            f"{BACKEND_URL}/query",
                            json={
                                "query": query,
                                "agent": agent,
                                "session_id": st.session_state.session_id
                            },
                            timeout=120
                        )

                        if response.status_code == 200:
                            result = response.json()["result"]
                            st.markdown(result)
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result
                            })
                        else:
                            st.error(f"❌ {response.json()['detail']}")

                    except Exception as e:
                        st.error(f"❌ Error connecting to backend: {str(e)}")