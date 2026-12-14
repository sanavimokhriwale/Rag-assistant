"""FastAPI server: upload docs, chat, list/delete docs, serve the frontend."""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import rag

app = FastAPI(title="DocuChat")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
MAX_MB = 20


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    doc_ids: list[str] | None = None


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        if tmp_path.stat().st_size > MAX_MB * 1024 * 1024:
            raise HTTPException(413, f"File larger than {MAX_MB} MB")
        return rag.ingest(tmp_path, file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Empty question")
    try:
        return rag.answer(req.question, req.history, req.doc_ids)
    except KeyError:
        raise HTTPException(500, "GEMINI_API_KEY is not set (see .env.example)")
     except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")    


@app.get("/api/documents")
def documents():
    return rag.list_documents()


@app.delete("/api/documents/{doc_id}")
def delete(doc_id: str):
    rag.delete_document(doc_id)
    return {"deleted": doc_id}


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
