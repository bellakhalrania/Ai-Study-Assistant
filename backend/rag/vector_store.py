import os
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")

def create_store(chunks: list[str], name: str):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_texts(chunks, embeddings, persist_directory=DB_PATH, collection_name=name)
    return db

def load_store(name: str):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings, collection_name=name)
    return db

def get_retriever(name: str):
    db = load_store(name)
    return db.as_retriever()