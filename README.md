# Resume Screening with RAG (FastAPI + React + Chroma + Groq)

AI-powered resume screening tool where a recruiter uploads a resume + job description, gets an instant match score with strengths/gaps/insights, and can chat with a strict RAG agent that answers questions **only** from the resume.

## What this project does

- Upload **1 resume** and **1 job description** (PDF/TXT) or paste text
- Parse and chunk text, generate embeddings, store in a vector DB (Chroma)
- Compute a match score and generate:
  - Match score (0–100)
  - Strengths (skills/claims supported by resume)
  - Gaps (skills required by JD but missing in resume)
  - Key insights (LLM-generated if Groq is configured; deterministic fallback otherwise)
- Chat endpoint with **strict RAG**:
  - Embed question → vector search resume chunks → relevance check → Groq answer
  - If not supported by resume content, returns exactly:
    - `The resume does not contain information about this.`

## Tech stack

- Backend: Python + FastAPI
- Frontend: React (Vite)
- Vector DB: ChromaDB (persistent)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: Groq Chat Completions (model configurable)

## Repository structure

- backend/
  - main.py — FastAPI app (`/analyze`, `/chat`)
  - resume_analysis_agent.py — analysis + chunking + embeddings + scoring
  - resume_chat_agent.py — strict RAG chat + session memory
  - text_extract.py — PDF/TXT → text
  - requirements.txt
- frontend/
  - src/pages/Upload.jsx — upload + analysis view
  - src/pages/Chat.jsx — chat UI (stores session_id)

## Architecture overview

### Components

```mermaid
flowchart LR
  UI[React UI (Vite)] -->|/analyze| API[FastAPI]
  UI -->|/chat (session_id)| API

  API --> EX[Text Extractor\nPDF/TXT -> text]
  API --> ANALYSIS[ResumeAnalysisAgent]
  API --> CHAT[ResumeChatAgent]

  ANALYSIS --> EMB[Embedding Model\nMiniLM-L6-v2]
  CHAT --> EMB

  ANALYSIS --> CHROMA[(ChromaDB\nresume_chunks + jd_chunks)]
  CHAT --> CHROMA

  CHAT -->|retrieved chunks + question| GROQ[Groq LLM]
```

### RAG flow (chat)

```mermaid
sequenceDiagram
  participant U as User
  participant FE as Frontend
  participant API as FastAPI
  participant V as Chroma Vector DB
  participant L as Groq LLM

  U->>FE: Ask a question
  FE->>API: POST /chat {question, session_id?}
  API->>V: Embed question + query top_k resume chunks
  V-->>API: Retrieved chunks + similarity
  alt Relevant
    API->>L: Prompt(question + retrieved chunks + brief history)
    L-->>API: Answer
    API-->>FE: {answer, session_id}
  else Not relevant
    API-->>FE: {"The resume does not contain information about this.", session_id}
  end
```

## Local setup

### Prerequisites

- Python 3.10+ recommended
- Node.js 18+ recommended

### 1) Backend

From the repo root:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional (improves PDF extraction quality):
# pip install pdfplumber

# Configure Groq (required for chat + LLM insights)
# Create backend/.env with:
# GROQ_API_KEY=your_key_here
# GROQ_MODEL=llama-3.1-8b-instant

uvicorn main:app --reload --port 8000
```

Backend runs at `http://localhost:8000`.

### 2) Frontend

In a separate terminal:

```powershell
cd frontend
npm install

# Optional: point UI to a different backend URL
# Create frontend/.env with:
# VITE_API_BASE=http://localhost:8000

npm run dev
```

Frontend runs at the URL Vite prints (usually `http://localhost:5173`).

## Environment variables

### Backend (backend/.env)

- `GROQ_API_KEY` (required for chat + LLM insights)
- `GROQ_MODEL` (optional; default: `llama-3.1-8b-instant`)
- `DEBUG_RAG` (optional; `true`/`1` prints retrieval debug logs)

### Frontend (frontend/.env)

- `VITE_API_BASE` (optional; default: `http://localhost:8000`)

## API documentation

### POST /analyze

Analyzes resume vs job description and persists embeddings into Chroma for later chat.

Accepts either files (PDF/TXT) **or** pasted text for each input.

**Multipart form fields**

- `resume_file`: file (optional)
- `job_description_file`: file (optional)
- `resume_text`: string (optional)
- `job_description_text`: string (optional)

Rules:
- Provide **resume_file OR resume_text**
- Provide **job_description_file OR job_description_text**

**Response**

```json
{
  "match_score": 75,
  "strengths": ["React", "Node.js"],
  "gaps": ["Kubernetes"],
  "key_insights": ["Strong match: ...", "...", "..."]
}
```

**Example (PowerShell)**

```powershell
curl -X POST http://localhost:8000/analyze `
  -F "resume_file=@C:\\path\\resume.pdf" `
  -F "job_description_file=@C:\\path\\jd.pdf"
```

### POST /chat

Strict RAG Q&A against the most recently analyzed resume.

**Request**

```json
{
  "question": "Does this candidate have a degree from a state university?",
  "session_id": null
}
```

**Response**

```json
{
  "answer": "...",
  "session_id": "<server-generated-session-id>"
}
```

Notes:
- Provide `session_id` on subsequent requests to maintain conversation context.
- If the resume does not contain enough evidence, the answer is exactly:
  - `The resume does not contain information about this.`

**Example**

```powershell
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d '{
  "question": "Do you think they can handle backend architecture?",
  "session_id": null
}'
```

## How “natural” chat answers stay strict

For questions like:
- “Does this candidate have a degree from a state university?”
- “Do you think they can handle backend architecture?”

The chat agent:
- retrieves the most relevant resume chunks,
- asks Groq to answer in a professional tone,
- but enforces: **no outside knowledge and no unsupported inference**.

If the resume text doesn’t explicitly support the claim, it returns the standard fallback message.

## Data storage

- ChromaDB lives in backend/chroma_db
- The latest analyzed resume `doc_id` is stored in backend/chroma_db/latest_resume.json
- Chat sessions are in-memory (per backend process) and expire after ~30 minutes of inactivity

## Troubleshooting

- Chat says Groq not configured:
  - Set `GROQ_API_KEY` in backend/.env and restart backend.
- PDF text extraction is poor:
  - Install `pdfplumber` (optional) or try a different PDF.
- Chat answers always fallback:
  - Run `/analyze` first, then ask questions.
  - Enable `DEBUG_RAG=true` to inspect retrieved chunks and similarity scores.

## Notes / limitations

- Chat is scoped to the **most recently analyzed resume** (by `latest_resume.json`).
- Session memory is in-process (clears on backend restart).
- This project intentionally prioritizes strict grounding over speculative answers.
