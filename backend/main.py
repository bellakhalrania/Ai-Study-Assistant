import os, shutil, tempfile
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
import asyncio

logging.getLogger("asyncio").setLevel(logging.CRITICAL)

_backend_dir = Path(__file__).resolve().parent
load_dotenv(_backend_dir / ".env")
load_dotenv(_backend_dir.parent / ".env")  # optional project-root .env

from ingestion.pdf_loader import load_pdf
from ingestion.url_loader import load_url as scrape_url
from rag.vector_store import create_store, load_store
from llm.summarizer import summarize
from llm.qa_chain import answer_question
from llm.quiz_generator import generate_quiz
from llm.mindmap_generator import generate_mindmap

app = FastAPI(title="AI Study Assistant")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    return {"message": "AI Study Assistant API", "docs": "/docs"}

@app.get("/health")
async def health():
    return {"status": "ok", "groq": bool(os.getenv("GROQ_API_KEY"))}

class UrlBody(BaseModel):
    url: str
    name: str

class AskBody(BaseModel):
    course: str
    question: str

@app.post("/upload-pdf")
async def upload_pdf(name: str, file: UploadFile = File(...)):
    suffix = Path(file.filename or "upload.pdf").suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        shutil.copyfileobj(file.file, tmp_file)
        tmp_path = tmp_file.name
    try:
        chunks = load_pdf(tmp_path)
        create_store(chunks, name)
        return {"status": "ok", "chunks": len(chunks)}
    finally:
        os.unlink(tmp_path)

"""@app.post("/load-url")
async def load_url(body: UrlBody):
    chunks = scrape_url(body.url)
    create_store(chunks, body.name)
    return {"status": "ok", "chunks": len(chunks)}
"""

@app.post("/load-url")
async def load_url(body: UrlBody):
    _require_groq_key()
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

def _require_groq_key():
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY manquante. Créez backend/.env avec votre clé Groq (https://console.groq.com).",
        )

@app.get("/summary/{course}")
async def get_summary(course: str):
    _require_groq_key()
    try:
        db = load_store(course)
        docs = db.get()["documents"]
        if not docs:
            raise HTTPException(status_code=404, detail=f"Aucun document pour le cours « {course} ».")
        text = "\n".join(docs[:30])
        table = summarize(text)
        return {"summary": table}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Cours introuvable : {course}") from e

@app.get("/quiz/{course}")
async def get_quiz(course: str, num_questions: int = 5):
    _require_groq_key()
    num_questions = max(3, min(num_questions, 10))
    try:
        db = load_store(course)
        docs = db.get()["documents"]
        if not docs:
            raise HTTPException(status_code=404, detail=f"Aucun document pour le cours « {course} ».")
        text = "\n".join(docs[:30])
        quiz = generate_quiz(text, num_questions=num_questions)
        return quiz
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"Erreur de génération du quiz : {e}") from e
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Cours introuvable : {course}") from e

@app.get("/mindmap/{course}")
async def get_mindmap(course: str):
    _require_groq_key()
    try:
        db = load_store(course)
        docs = db.get()["documents"]
        if not docs:
            raise HTTPException(status_code=404, detail=f"Aucun document pour le cours « {course} ».")
        text = "\n".join(docs[:30])
        return generate_mindmap(text)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"Erreur de génération de la carte mentale : {e}") from e
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Cours introuvable : {course}") from e

@app.post("/ask")
async def ask(body: AskBody):
    _require_groq_key()
    try:
        answer, docs = answer_question(body.course, body.question)
        return {
            "answer": answer,
            "sources": [d.page_content[:200] for d in docs],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
