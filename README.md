# DocuChat: RAG Document Assistant

Upload PDFs/DOCX/TXT and chat with them. Answers are grounded in your documents and cite the file and page.

**Stack:** FastAPI, ChromaDB (local MiniLM embeddings), Gemini API, vanilla JS frontend.

## Run
```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example ../.env                          # then paste your GEMINI_API_KEY
uvicorn app:app --reload
```
Open http://localhost:8000

## Evaluate retrieval
Upload your docs, write questions in `backend/eval_questions.json`, then `python evaluate.py`.

## Pipeline
Upload -> extract text -> chunk (800 chars, 150 overlap) -> embed -> ChromaDB -> retrieve top 5 -> similarity threshold -> Gemini answer with citations.
