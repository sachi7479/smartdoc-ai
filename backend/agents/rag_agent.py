# backend/agents/rag_agent.py

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from backend.vectorstore.indexer import load_vectorstore
from backend.memory.store import get_memory


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""
You are a helpful assistant. Use the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Chat History:
{chat_history}

Context:
{context}

Question: {question}

Answer:
"""
)


def get_llm():
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.2
    )


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def format_chat_history(messages) -> str:
    # Convert ChatMessageHistory messages to readable string
    formatted = ""
    for msg in messages[-10:]:  # last 10 messages only
        role = "Human" if msg.type == "human" else "Assistant"
        formatted += f"{role}: {msg.content}\n"
    return formatted


def run_rag_agent(query: str, session_id: str) -> str:
    # Step 1: Load vectorstore and retriever
    vectorstore = load_vectorstore(session_id)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Step 2: Get chat history for this session
    memory = get_memory(session_id)
    chat_history = format_chat_history(memory.messages)

    # Step 3: Get LLM
    llm = get_llm()

    # Step 4: Build LCEL chain
    chain = (
        {
            "context": retriever | format_docs,
            "chat_history": lambda _: chat_history,
            "question": RunnablePassthrough()
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    # Step 5: Run chain
    answer = chain.invoke(query)

    # Step 6: Save exchange to ChatMessageHistory
    memory.add_user_message(query)
    memory.add_ai_message(answer)

    return answer