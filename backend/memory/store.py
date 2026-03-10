# backend/memory/store.py

from langchain_community.chat_message_histories import ChatMessageHistory

# Key = session_id, Value = ChatMessageHistory object
# ChatMessageHistory stores messages in LangChain's native format
# This lives in RAM — Phase 2 we'll replace with DynamoDB
_memory_store: dict[str, ChatMessageHistory] = {}

MAX_HISTORY = 10  # keep last 10 exchanges (20 messages — human + ai)


def get_memory(session_id: str) -> ChatMessageHistory:
    # Create new history for this session if it doesn't exist
    if session_id not in _memory_store:
        _memory_store[session_id] = ChatMessageHistory()
    return _memory_store[session_id]


def clear_memory(session_id: str):
    if session_id in _memory_store:
        del _memory_store[session_id]