import sys
print("Python version:", sys.version)

import langchain
print("✅ LangChain:", langchain.__version__)

import langgraph
print("✅ LangGraph: OK")

import fastapi
print("✅ FastAPI:", fastapi.__version__)

import streamlit
print("✅ Streamlit:", streamlit.__version__)

import faiss
print("✅ FAISS: OK")

import boto3
print("✅ Boto3:", boto3.__version__)

import groq
print("✅ Groq: OK")

import sentence_transformers
print("✅ Sentence Transformers:", sentence_transformers.__version__)

print("\n🎉 All packages installed successfully!")