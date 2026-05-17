import os, shutil
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from ingestion.pdf_loader import load_pdf
from ingestion.url_loader import load_url as scrape_url
from rag.vector_store import create_store, load_store, get_retriever
from llm.summarizer import summarize
from llm.qa_chain import build_qa_chain

app = FastAPI(title="AI Study Assistant")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return {"message": "AI Study Assistant API", "docs": "/docs"}

class UrlBody(BaseModel):
    url: str
    name: str

class AskBody(BaseModel):
    course: str
    question: str

@app.post("/upload-pdf")
async def upload_pdf(name: str, file: UploadFile = File(...)):
    tmp = f"/tmp/{file.filename}"
    with open(tmp, "wb") as f:
        shutil.copyfileobj(file.file, f)
    chunks = load_pdf(tmp)
    create_store(chunks, name)
    return {"status": "ok", "chunks": len(chunks)}

"""@app.post("/load-url")
async def load_url(body: UrlBody):
    chunks = scrape_url(body.url)
    create_store(chunks, body.name)
    return {"status": "ok", "chunks": len(chunks)}
"""

@app.post("/load-url")
async def load_url(body: UrlBody):
    chunks = scrape_url(body.url)
    create_store(chunks, body.name)
    
    # Ajouter cette ligne
    db = load_store(body.name)
    docs = db.get()["documents"][:30]
    summary = summarize("\n".join(docs))
    
    return {
        "status": "ok",
        "chunks": len(chunks),
        "summary": summary  # ← Nouveau
    }

@app.get("/summary/{course}")
async def get_summary(course: str):
    db = load_store(course)
    docs = db.get()["documents"]
    text = "\n".join(docs[:30])
    table = summarize(text)
    return {"summary": table}

@app.post("/ask")
async def ask(body: AskBody):
    retriever = get_retriever(body.course)
    docs = retriever.invoke(body.question)
    chain = build_qa_chain(retriever)
    answer = chain.invoke(body.question)
    return {
        "answer": answer,
        "sources": [d.page_content[:200]
                    for d in docs]
    }
