# backend/agents/action_agent.py

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from backend.vectorstore.indexer import load_and_split_document


# PromptTemplate lets us define a reusable prompt with variables
# {text} is a placeholder — gets filled with actual document content at runtime
ACTION_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""
You are an expert assistant. Read the document content below carefully.
Extract ALL action items, tasks, todos, deadlines, and next steps.
Format them as a clean numbered list. Be specific and concise.

Document:
{text}

Action Items:
"""
)


def get_llm():
    # temperature=0.1 → very low, we want precise extraction not creativity
    # action items must be accurate, not paraphrased or invented
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.1
    )


def run_action_agent(file_path: str) -> str:
    # Step 1: Load and split document into chunks
    docs = load_and_split_document(file_path)

    # Step 2: Take only first 6 chunks to stay within context limit
    # Action items are usually in the beginning of documents
    # (meeting notes, project docs, emails)
    first_six_chunks = docs[:6]

    # Step 3: Join chunks into one plain text string
    # because our prompt expects a single {text} variable, not a list
    full_text = "\n".join([doc.page_content for doc in first_six_chunks])

    # Step 4: Get LLM
    llm = get_llm()

    # Step 5: Connect prompt → LLM using the | (pipe) operator
    # This is LangChain Expression Language (LCEL)
    # Think of it like a pipeline: prompt fills in → passes to LLM → get response
    chain = ACTION_PROMPT | llm

    # Step 6: Invoke with our text
    result = chain.invoke({"text": full_text})

    # .content extracts the text from the LLM response object
    return result.content