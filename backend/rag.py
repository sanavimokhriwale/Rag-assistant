"""Core RAG logic: load -> chunk -> embed -> store -> retrieve -> generate."""
import os
import uuid
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from docx import Document as DocxDocument
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # characters shared between neighbouring chunks
TOP_K = 5               # chunks sent to the LLM
MIN_SIMILARITY = 0.15   # below this we say "I don't know" (tune with evaluate.py)

# ---- Vector store (embeddings run locally, no API cost) ----
_chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
_embed = embedding_functions.DefaultEmbeddingFunction()  # all-MiniLM-L6-v2 (ONNX)
collection = _chroma.get_or_create_collection(
    name="docs", embedding_function=_embed, metadata={"hnsw:space": "cosine"}
)

_llm = None


def llm():
    global _llm
    if _llm is None:
        _llm = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _llm


# ---- 1. Load ----
def extract_pages(path: Path, filename: str) -> list[tuple[int, str]]:
    """Return a list of (page_number, text)."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        reader = PdfReader(str(path))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if ext in ("txt", "md"):
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    if ext == "docx":
        doc = DocxDocument(str(path))
        return [(1, "\n".join(p.text for p in doc.paragraphs))]
    raise ValueError(f"Unsupported file type: .{ext}")


# ---- 2. Chunk ----
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())  # normalise whitespace
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # try not to cut a word in half
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---- 3. Embed + store ----
def ingest(path: Path, filename: str) -> dict:
    doc_id = uuid.uuid4().hex[:12]
    ids, texts, metas = [], [], []
    n = 0
    for page_no, page_text in extract_pages(path, filename):
        for chunk in chunk_text(page_text):
            ids.append(f"{doc_id}-{n}")
            texts.append(chunk)
            metas.append({"doc_id": doc_id, "filename": filename, "page": page_no, "chunk": n})
            n += 1
    if not texts:
        raise ValueError("No extractable text found (scanned PDF? try OCR).")
    collection.add(ids=ids, documents=texts, metadatas=metas)  # Chroma embeds for us
    return {"doc_id": doc_id, "filename": filename, "chunks": len(texts)}


def list_documents() -> list[dict]:
    data = collection.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for m in data["metadatas"]:
        d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "filename": m["filename"], "chunks": 0})
        d["chunks"] += 1
    return list(docs.values())


def delete_document(doc_id: str) -> None:
    collection.delete(where={"doc_id": doc_id})


# ---- 4. Retrieve ----
def retrieve(question: str, k: int = TOP_K, doc_ids: list[str] | None = None) -> list[dict]:
    if collection.count() == 0:
        return []
    where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
    res = collection.query(query_texts=[question], n_results=k, where=where,
                           include=["documents", "metadatas", "distances"])
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": text, "filename": meta["filename"], "page": meta["page"],
                     "similarity": round(1 - dist, 3)})
    return hits


# ---- 5. Generate ----
def _history_text(history: list[dict], n: int = 6) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-n:])


def condense_question(question: str, history: list[dict]) -> str:
    """Rewrite a follow-up ('what about its limits?') into a standalone question."""
    if not history:
        return question
    prompt = (
        "Rewrite the last user question so it is fully self-contained, using the chat history "
        "for context. Return ONLY the rewritten question.\n\n"
        f"History:\n{_history_text(history)}\n\nQuestion: {question}"
    )
    try:
        return llm().models.generate_content(model=MODEL, contents=prompt).text.strip()
    except Exception:
        return question


PROMPT = """You are a document assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say: "If the context only partly answers the question, answer with what 
it does say and mention what is missing. 
Only if the context is completely unrelated, say: "I couldn't find that in the uploaded documents.""
Cite sources like [filename, p.N] after the statements they support. Be concise.

Context:
{context}

Chat history:
{history}

Question: {question}
Answer:"""


def answer(question: str, history: list[dict], doc_ids: list[str] | None = None) -> dict:
    standalone = condense_question(question, history)
    hits = retrieve(standalone, doc_ids=doc_ids)
    good = [h for h in hits if h["similarity"] >= MIN_SIMILARITY]
    if not good:
        return {"answer": "I couldn't find that in the uploaded documents.", "sources": [],
                "rewritten_question": standalone}
    context = "\n\n".join(f"[{h['filename']}, p.{h['page']}]\n{h['text']}" for h in good)
    prompt = PROMPT.format(context=context, history=_history_text(history) or "(none)",
                           question=question)
    text = llm().models.generate_content(model=MODEL, contents=prompt).text
    return {"answer": text, "sources": good, "rewritten_question": standalone}
