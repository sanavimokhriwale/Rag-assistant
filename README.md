# DocuChat: RAG Document Assistant

DocuChat is a web app that lets you chat with your own documents. You upload a PDF, Word file, or text file, ask a question in plain English, and the app answers using only the content of your documents. Every answer shows the file name and page number it came from, so you can verify it.

The project uses **Retrieval-Augmented Generation (RAG)**. Instead of asking an AI model to answer from memory, which can lead to made-up answers, the app first finds the most relevant passages in your documents and gives only those to the model.


## Features

- Upload PDF, DOCX, TXT, and MD files with drag and drop
- Ask questions in a chat interface with conversation memory (follow-up questions work)
- Answers include citations: file name, page number, and match score
- Guardrail: if nothing in your documents matches the question well enough, the app says it couldn't find the answer instead of guessing
- Manage documents: list and delete uploaded files
- Retrieval evaluation script to measure and improve search quality

## How it works

1. **Upload and extract.** When you upload a file, the backend reads the text of every page.
2. **Chunking.** The text is split into overlapping pieces of about 800 characters (150 characters of overlap), so a sentence cut at the edge of one piece still appears in the next.
3. **Embedding.** Each chunk is converted into a list of numbers (a vector) by a small local embedding model, `all-MiniLM-L6-v2`. Chunks with similar meaning get similar vectors. This runs on your computer and costs nothing.
4. **Storage.** The vectors, along with the file name and page number of each chunk, are stored in ChromaDB, a local vector database.
5. **Question rewriting.** If you ask a follow-up such as "what about its limits?", Gemini rewrites it into a standalone question using the chat history.
6. **Retrieval.** Your question is embedded the same way, and ChromaDB returns the 5 chunks whose meaning is closest (cosine similarity).
7. **Threshold check.** Chunks below a minimum similarity score are discarded. If none remain, the app replies that it couldn't find the answer.
8. **Generation.** The remaining chunks and your question are sent to the Gemini API with instructions to answer only from the given context and to cite sources.
9. **Response.** The answer is shown with the list of source chunks.

```
Upload -> Extract text -> Chunk -> Embed -> ChromaDB
Question -> Embed -> Retrieve top 5 -> Similarity filter -> Gemini -> Answer + sources
```

## Tech stack

| Part | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Vector database | ChromaDB (local, persistent) |
| Embeddings | all-MiniLM-L6-v2 (runs locally) |
| LLM | Google Gemini API |
| Document parsing | pypdf, python-docx |
| Frontend | HTML, CSS, vanilla JavaScript |

## Project structure

```
Rag-assistant/
├── backend/
│   ├── app.py               # FastAPI server and API endpoints
│   ├── rag.py               # chunking, embedding, retrieval, generation
│   ├── evaluate.py          # retrieval evaluation (Hit@K)
│   ├── eval_questions.json  # your test questions
│   └── requirements.txt
├── frontend/
│   └── index.html           # chat interface
├── data/
│   └── rag_intro.txt        # small sample document
├── .env.example
└── README.md
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/upload` | Upload and index a document |
| POST | `/api/chat` | Ask a question, get an answer with sources |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{id}` | Remove a document |

## Run it locally

Requirements: Python 3.11 or 3.12 (recommended) and a free Gemini API key from https://aistudio.google.com/apikey

```bash
git clone https://github.com/sanavimokhriwale/Rag-assistant.git
cd Rag-assistant/backend
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a file named `.env` in the project root (copy `.env.example`) and add your key:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Start the server and open http://localhost:8000:

```bash
python -m uvicorn app:app
```

The first upload is slow because the embedding model is downloaded once. Never commit your `.env` file.

## Evaluating retrieval quality

`evaluate.py` measures how often the correct passage appears in the top 5 results.

1. Upload your documents.
2. Add questions to `backend/eval_questions.json`, each with a `question` and an `expected_keyword` that must appear in the correct passage.
3. Run `python evaluate.py` from the `backend` folder.

Results from my experiments:

| Chunk size | Top K | Hit@5 |
|---|---|---|
| 500 | 5 | XX% |
| 800 | 5 | XX% |
| 1200 | 5 | XX% |

## Limitations

- Scanned PDFs (images without selectable text) are not supported because there is no OCR step.
- Text inside Word tables may not be extracted.
- Questions like "summarize the whole document" work poorly, because only the 5 best-matching chunks are used.

## Future improvements

- Hybrid search (keyword plus vector) and a re-ranking model
- Streaming responses
- Summarize-document feature
- OCR for scanned files
- Docker setup and online deployment
- User login and per-user document storage

## Author

Built by Sanavi.
