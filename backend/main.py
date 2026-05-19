import os
import json
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from resume_analysis_agent import ResumeAnalysisAgent
from resume_chat_agent import ResumeChatAgent
from text_extract import extract_text_from_upload

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_agent = ResumeAnalysisAgent(
    chroma_path=os.path.join(os.path.dirname(__file__), "chroma_db"),
)

_chat_agent = ResumeChatAgent(
    chroma_path=os.path.join(os.path.dirname(__file__), "chroma_db"),
    similarity_threshold=0.35,  # Balanced threshold for relevance (0.35 = ~65% cosine similarity)
    top_k=5,  # Retrieve top 5 resume chunks
)


def _persist_latest_resume_doc_id(resume_doc_id: str | None) -> None:
    if not resume_doc_id:
        return
    try:
        chroma_path = os.path.join(os.path.dirname(__file__), "chroma_db")
        os.makedirs(chroma_path, exist_ok=True)
        meta_path = os.path.join(chroma_path, "latest_resume.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"resume_doc_id": resume_doc_id, "timestamp": time.time()}, f)
    except Exception:
        # Best effort only
        pass


@app.get("/")
def root():
    return {"status": "backend running"}


# Pydantic models for chat
class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


class ChatResponseModel(BaseModel):
    answer: str
    session_id: str | None = None


@app.post("/chat", response_model=ChatResponseModel)
async def chat(request: ChatRequest):
    """
    Strict RAG-based chat endpoint for resume Q&A.
    
    Pipeline:
    1. Embed user question
    2. Retrieve TOP-K resume chunks from vector DB
    3. Check relevance (similarity >= 0.35, ~65% cosine similarity)
    4. If relevant: Generate answer using LLM with retrieved context
    5. If not relevant: Return "The resume does not contain information about this."
    
    CRITICAL: Answers are ONLY based on resume content. No hallucination.
    """
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    response = _chat_agent.chat(request.question, session_id=request.session_id)
    return ChatResponseModel(answer=response.answer, session_id=response.session_id)


@app.post("/analyze")
async def analyze(
    resume_file: UploadFile | None = File(default=None),
    job_description_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    job_description_text: str | None = Form(default=None),
):
    """Analysis-only endpoint.

    Accepts either files (PDF/TXT) or pasted text for each input.
    Persists chunk embeddings into ChromaDB for future RAG usage.
    """

    if resume_file is None and not (resume_text and resume_text.strip()):
        raise HTTPException(status_code=400, detail="Provide resume_file or resume_text")
    if job_description_file is None and not (job_description_text and job_description_text.strip()):
        raise HTTPException(status_code=400, detail="Provide job_description_file or job_description_text")

    if resume_file is not None:
        resume_bytes = await resume_file.read()
        resume_raw = extract_text_from_upload(resume_file.filename or "resume.pdf", resume_bytes)
    else:
        resume_raw = resume_text or ""

    if job_description_file is not None:
        jd_bytes = await job_description_file.read()
        jd_raw = extract_text_from_upload(job_description_file.filename or "jd.pdf", jd_bytes)
    else:
        jd_raw = job_description_text or ""

    result = _agent.analyze(resume_text=resume_raw, jd_text=jd_raw)

    # Persist the latest resume doc_id so /chat can retrieve from the correct resume only.
    _persist_latest_resume_doc_id(_agent.get_last_resume_doc_id())

    return {
        "match_score": result.match_score,
        "strengths": result.strengths,
        "gaps": result.gaps,
        "key_insights": result.key_insights,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
