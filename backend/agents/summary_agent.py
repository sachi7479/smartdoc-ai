# backend/agents/summary_agent.py

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from backend.vectorstore.indexer import load_and_split_document

# Modern approach — no load_summarize_chain needed
# We manually implement map_reduce using LCEL pipes

MAP_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""
Summarize the following document chunk concisely in 2-3 sentences:

{text}

Summary:
"""
)

REDUCE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""
You have been given multiple summaries of different parts of a document.
Combine them into one final, coherent, well-structured summary.

Summaries:
{text}

Final Summary:
"""
)


def get_llm():
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.3
    )


def run_summary_agent(file_path: str) -> str:
    # Step 1: Load and split document
    docs = load_and_split_document(file_path)
    llm = get_llm()

    # Step 2: MAP — summarize each chunk individually
    map_chain = MAP_PROMPT | llm
    mini_summaries = []
    for doc in docs:
        result = map_chain.invoke({"text": doc.page_content})
        mini_summaries.append(result.content)

    # Step 3: REDUCE — combine all mini summaries into one final summary
    combined = "\n\n".join(mini_summaries)
    reduce_chain = REDUCE_PROMPT | llm
    final_result = reduce_chain.invoke({"text": combined})

    return final_result.content