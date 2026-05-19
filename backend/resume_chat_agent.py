"""
Strict RAG-based chat agent for resume Q&A.

CRITICAL RULES:
1. Answers MUST be based ONLY on resume content retrieved from vector DB
2. If information is NOT in the resume, MUST return: "The resume does not contain information about this."
3. NO hallucination or inference beyond retrieved context
4. RAG pipeline: Question Embedding → Vector Search → Relevance Check → LLM (if relevant)
"""

from __future__ import annotations

import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Literal

import json

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv


@dataclass(frozen=True)
class ChatResponse:
    """Response from the chat agent."""
    answer: str
    session_id: str | None = None


@dataclass
class _SessionState:
    session_id: str
    resume_doc_id: str
    created_at: float
    last_used_at: float
    # OpenAI-style messages: {"role": "user"|"assistant", "content": "..."}
    messages: list[dict[str, str]]


class ResumeChatAgent:
    """
    Strict RAG-based chat agent that answers questions about resume content ONLY.
    
    Pipeline:
    1. Embed the user's question
    2. Retrieve TOP-K resume chunks from vector DB
    3. Check relevance (similarity threshold)
    4. If relevant: Call LLM with retrieved context + strict prompt
    5. If not relevant: Return "The resume does not contain information about this."
    """

    def __init__(
        self,
        *,
        chroma_path: str,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        groq_model: str = "llama-3.1-8b-instant",
        similarity_threshold: float = 0.35,
        top_k: int = 5,
        session_ttl_seconds: int = 60 * 30,
        max_history_messages: int = 12,
    ) -> None:
        """
        Initialize the chat agent.
        
        Args:
            chroma_path: Path to ChromaDB storage
            embedding_model_name: Sentence transformer model for embeddings
            groq_model: Groq model for LLM generation
            similarity_threshold: Minimum similarity score (0.35 default) to consider relevant
            top_k: Number of chunks to retrieve from vector DB
        """
        load_dotenv()
        
        self._chroma_path = chroma_path
        self._embedding_model_name = embedding_model_name
        self._groq_model = os.getenv("GROQ_MODEL", groq_model).strip() or groq_model
        self._similarity_threshold = similarity_threshold
        self._top_k = top_k

        self._session_ttl_seconds = int(session_ttl_seconds)
        self._max_history_messages = int(max_history_messages)
        
        os.makedirs(self._chroma_path, exist_ok=True)
        
        # Initialize ChromaDB client
        self._chroma = chromadb.PersistentClient(
            path=self._chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Ensure cosine metric. Older collections may have been created with default L2.
        self._resume_col = self._get_or_recreate_cosine_collection("resume_chunks")
        
        self._embedder = None
        self._groq_client = None
        self._groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

        self._debug = os.getenv("DEBUG_RAG", "").strip().lower() in {"1", "true", "yes"}

        # In-process chat sessions (good enough for the assessment/demo).
        self._sessions: dict[str, _SessionState] = {}
        self._sessions_lock = threading.RLock()

    def _get_or_recreate_cosine_collection(self, name: str):
        try:
            col = self._chroma.get_collection(name=name)
            meta = col.metadata or {}
            space = meta.get("hnsw:space")
            if space != "cosine":
                self._chroma.delete_collection(name=name)
                col = None
        except Exception:
            col = None

        if col is None:
            col = self._chroma.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

        return col

    def _latest_resume_doc_id(self) -> str | None:
        """Reads the latest analyzed resume doc_id persisted by the /analyze endpoint."""

        try:
            meta_path = os.path.join(self._chroma_path, "latest_resume.json")
            if not os.path.exists(meta_path):
                return None
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            doc_id = (data or {}).get("resume_doc_id")
            return str(doc_id) if doc_id else None
        except Exception:
            return None

    def _get_embedder(self):
        """Lazy load sentence transformer."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self._embedding_model_name)
            except Exception as e:
                raise RuntimeError(
                    "Embeddings model is not available. "
                    "Fix: ensure backend dependencies are installed (pip install -r requirements.txt) and restart the backend. "
                    f"Details: {e}"
                )
        return self._embedder

    def _get_groq_client(self):
        """Lazy load Groq client."""
        if not self._groq_api_key:
            return None
        if self._groq_client is None:
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=self._groq_api_key)
            except Exception as e:
                raise RuntimeError(
                    "Groq client could not be initialized. "
                    "Fix: install groq (pip install groq) and set GROQ_API_KEY in backend/.env, then restart backend. "
                    f"Details: {e}"
                )
        return self._groq_client

    def _cleanup_sessions(self) -> None:
        now = time.time()
        with self._sessions_lock:
            stale = [
                sid
                for sid, st in self._sessions.items()
                if (now - st.last_used_at) > self._session_ttl_seconds
            ]
            for sid in stale:
                self._sessions.pop(sid, None)

    def _new_session(self, *, resume_doc_id: str) -> _SessionState:
        sid = uuid.uuid4().hex
        now = time.time()
        return _SessionState(
            session_id=sid,
            resume_doc_id=resume_doc_id,
            created_at=now,
            last_used_at=now,
            messages=[],
        )

    def _get_or_create_session(self, *, session_id: str | None, resume_doc_id: str) -> _SessionState:
        self._cleanup_sessions()
        with self._sessions_lock:
            if session_id:
                st = self._sessions.get(session_id)
                if st and st.resume_doc_id == resume_doc_id:
                    st.last_used_at = time.time()
                    return st

            st = self._new_session(resume_doc_id=resume_doc_id)
            self._sessions[st.session_id] = st
            return st

    def _append_history(self, st: _SessionState, *, role: Literal["user", "assistant"], content: str) -> None:
        text = (content or "").strip()
        if not text:
            return
        with self._sessions_lock:
            st.messages.append({"role": role, "content": text})
            if len(st.messages) > self._max_history_messages:
                st.messages = st.messages[-self._max_history_messages :]
            st.last_used_at = time.time()

    def _history_for_llm(self, st: _SessionState, *, max_messages: int = 8) -> list[dict[str, str]]:
        with self._sessions_lock:
            if not st.messages:
                return []
            return list(st.messages[-min(max_messages, len(st.messages)) :])

    def _history_augmented_query(self, st: _SessionState, question: str) -> str:
        # Improves retrieval for follow-ups ("What about that?", "Which university?", etc.)
        with self._sessions_lock:
            prev_user = [m["content"] for m in st.messages if m.get("role") == "user"]
        tail = prev_user[-3:]
        if not tail:
            return question
        return f"Conversation context: {' | '.join(tail)}\nCurrent question: {question}"

    def _embed_question(self, question: str) -> list[float]:
        """
        STEP 1: Embed the user's question.
        
        Args:
            question: User's question
            
        Returns:
            Embedding vector
        """
        embedder = self._get_embedder()
        # Normalize embeddings for cosine similarity
        vectors = embedder.encode([question], normalize_embeddings=True, show_progress_bar=False)
        return vectors[0].tolist()

    def _retrieve_resume_chunks(self, question_embedding: list[float]) -> tuple[list[str], list[float]]:
        """
        STEP 2: Query vector DB for relevant resume chunks.
        
        Args:
            question_embedding: Embedded question vector
            
        Returns:
            Tuple of (documents, similarity_scores)
        """
        # Re-open collection every time so we always query the latest vectors.
        # This also handles the case where /analyze deleted & recreated collections.
        self._resume_col = self._get_or_recreate_cosine_collection("resume_chunks")

        # Query ONLY resume collection (not JD)
        where = None
        latest_doc_id = self._latest_resume_doc_id()
        if latest_doc_id:
            where = {"doc_id": latest_doc_id}

        results = self._resume_col.query(
            query_embeddings=[question_embedding],
            n_results=self._top_k,
            where=where,
            include=["documents", "distances"],
        )
        
        documents = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        # Convert cosine distance to similarity: similarity = 1 - distance
        similarities = [1.0 - d for d in distances]
        
        if self._debug:
            print(f"DEBUG_RAG: latest_doc_id={latest_doc_id!r}")
            print(f"DEBUG_RAG: Retrieved {len(documents)} chunks")
            print(f"DEBUG_RAG: distances={distances}")
            print(f"DEBUG_RAG: similarities={similarities}")
            print(f"DEBUG_RAG: max_similarity={max(similarities) if similarities else 0.0}")
            print(f"DEBUG_RAG: threshold={self._similarity_threshold}")
        
        return documents, similarities

    def _check_relevance(self, similarities: list[float]) -> bool:
        """
        STEP 3: Check if retrieved chunks are relevant based on threshold.
        
        Args:
            similarities: List of similarity scores
            
        Returns:
            True if at least one chunk meets threshold, False otherwise
        """
        if not similarities:
            return False
        
        # Check if best match exceeds threshold
        max_similarity = max(similarities)
        return max_similarity >= self._similarity_threshold

    def _keywords_from_question(self, question: str) -> set[str]:
        """Extracts non-trivial keywords from a question for light lexical matching.

        This is used as a secondary relevance signal, mainly to support very short
        recruiter queries like "education details" or "skills".
        """

        words = re.findall(r"[a-z0-9]+", (question or "").lower())
        if not words:
            return set()

        stop = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "based",
            "can",
            "candidate",
            "details",
            "do",
            "does",
            "for",
            "from",
            "have",
            "he",
            "her",
            "his",
            "how",
            "i",
            "in",
            "info",
            "information",
            "is",
            "it",
            "me",
            "my",
            "of",
            "on",
            "please",
            "provide",
            "question",
            "regarding",
            "related",
            "resume",
            "she",
            "tell",
            "the",
            "their",
            "them",
            "this",
            "to",
            "what",
            "where",
            "which",
            "who",
            "why",
            "with",
            "you",
            "your",
        }

        def _normalize_token(tok: str) -> str:
            t = (tok or "").strip().lower()
            if not t:
                return ""

            # crude stemming/singularization for common recruiter queries
            if len(t) >= 5 and t.endswith("ies"):
                t = t[:-3] + "y"  # companies -> company
            elif len(t) >= 5 and t.endswith("sses"):
                t = t[:-2]  # classes -> class
            elif len(t) >= 5 and t.endswith("xes"):
                t = t[:-2]  # boxes -> box
            elif len(t) >= 5 and t.endswith("ses"):
                t = t[:-2]  # uses -> use
            elif len(t) >= 4 and t.endswith("s") and not t.endswith("ss"):
                t = t[:-1]  # internships -> internship

            # remove a few common suffixes
            for suf in ("ing", "ed"):
                if len(t) >= 6 and t.endswith(suf):
                    t = t[: -len(suf)]
                    break

            return t

        # Keep only meaningful tokens.
        base = {w for w in words if len(w) >= 4 and w not in stop}
        kws = {_normalize_token(w) for w in base}
        kws.discard("")

        # Expand a few high-value synonyms so section-style questions match.
        # This remains strict because we only search within retrieved resume chunks.
        synonyms: dict[str, set[str]] = {
            "education": {"education", "degree", "university", "college", "cgpa", "gpa"},
            "experience": {"experience", "internship", "intern", "employment", "work", "role"},
            "internship": {"internship", "intern"},
            "project": {"project", "projects"},
            "skill": {"skill", "skills", "tool", "tools", "technology", "technologies"},
            "certification": {"certification", "certificate", "certifications", "certificates"},
        }

        expanded: set[str] = set(kws)
        for k in list(kws):
            expanded |= synonyms.get(k, set())

        # Normalize expanded tokens too.
        expanded_norm = {_normalize_token(t) for t in expanded}
        expanded_norm.discard("")
        return expanded_norm

    def _is_short_question(self, question: str) -> bool:
        text = (question or "").strip()
        if not text:
            return True

        # Treat questions as "short" when they are brief OR when they contain
        # only a couple of meaningful keywords (common recruiter usage).
        words = re.findall(r"[a-z0-9]+", text.lower())
        keywords = self._keywords_from_question(text)
        return len(words) <= 8 or len(text) <= 60 or len(keywords) <= 2

    def _check_relevance_with_fallback(self, question: str, similarities: list[float], retrieved_chunks: list[str]) -> bool:
        """Relevance check with a safe lexical fallback.

        The cosine similarity threshold can be too strict for very short queries
        (e.g. "education details") even when the resume clearly contains the section.
        For short questions, we allow a keyword overlap signal against the retrieved
        chunks to pass relevance.
        """

        if self._check_relevance(similarities):
            return True

        if not retrieved_chunks:
            return False

        if not self._is_short_question(question):
            return False

        keywords = self._keywords_from_question(question)
        if not keywords:
            return False

        haystack = "\n".join(retrieved_chunks).lower()
        hit = any(k in haystack for k in keywords)

        # Guardrail: require at least a weak semantic match as well so we don't
        # accept unrelated chunks that happen to contain a generic keyword.
        max_similarity = max(similarities) if similarities else 0.0
        # Empirically, short section-style questions can produce cosine similarities
        # around ~0.15–0.25 against the most relevant resume chunk.
        weak_semantic_ok = max_similarity >= min(0.12, self._similarity_threshold)

        if self._debug:
            print(
                "DEBUG_RAG: short_question=True "
                f"keywords={sorted(keywords)} keyword_hit={hit} max_similarity={max_similarity} weak_semantic_ok={weak_semantic_ok}"
            )

        return hit and weak_semantic_ok

    def _generate_answer(self, question: str, retrieved_chunks: list[str], *, history: list[dict[str, str]] | None = None) -> str:
        """
        STEP 4: Generate answer using LLM with strict prompt.
        
        Args:
            question: Original user question
            retrieved_chunks: Retrieved resume chunks
            
        Returns:
            LLM-generated answer or fallback message
        """
        # If Groq is not configured, do not pretend the resume lacks info.
        if not self._groq_api_key:
            return (
                "Chat LLM is not configured (missing GROQ_API_KEY). "
                "Fix: add GROQ_API_KEY to backend/.env and restart the backend."
            )

        client = self._get_groq_client()
        
        # Combine retrieved chunks into context
        context = "\n\n---\n\n".join(retrieved_chunks)
        
        # Prompt: natural responses, but still STRICTLY grounded in retrieved resume context.
        system_prompt = """You are an assistant helping a recruiter answer questions about a candidate's resume.

    Hard rules:
    1) Use ONLY the RESUME CONTEXT provided. Do not use outside knowledge.
    2) If the resume context does not contain enough information to answer, respond EXACTLY with:
       "The resume does not contain information about this."
    3) Do not invent facts, dates, employers, degrees, locations, or skills.

    Guidance:
    - Be natural and professional (1-4 short sentences).
    - For judgment questions like "Can they handle backend architecture?": ground your answer in specific resume evidence (projects, roles, responsibilities). If evidence is weak, say so.
    - Conversation history may be provided for reference resolution (e.g., "that project"), but it is NOT a source of truth."""

        user_prompt = f"""RESUME CONTEXT:
{context}

QUESTION:
{question}

Answer the question based ONLY on the resume context above. If the information is not present, respond with: "The resume does not contain information about this."

ANSWER:"""

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for m in (history or []):
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt})

        try:
            completion = client.chat.completions.create(
                model=self._groq_model,
                messages=messages,
                temperature=0.2,
                max_tokens=550,
            )
            
            answer = completion.choices[0].message.content.strip()
            
            # If LLM returns empty or generic fallback, return standard message
            if not answer or answer.lower() in ["n/a", "not available", "unknown"]:
                return "The resume does not contain information about this."
            
            return answer
            
        except Exception as e:
            # Do not return the RAG fallback for system errors.
            return (
                "Chat failed due to a backend error while calling Groq. "
                "Fix: verify GROQ_API_KEY is valid and the backend can reach Groq, then restart the backend. "
                f"Details: {e}"
            )

    def chat(self, question: str, *, session_id: str | None = None) -> ChatResponse:
        """
        Main chat method - implements full strict RAG pipeline.
        
        Args:
            question: User's question about the resume
            
        Returns:
            ChatResponse with answer
        """
        if not question or not question.strip():
            return ChatResponse(answer="Please provide a question about the resume.", session_id=session_id)
        
        question = question.strip()
        
        latest_doc_id = self._latest_resume_doc_id()
        if not latest_doc_id:
            return ChatResponse(
                answer="No resume data available. Please analyze a resume first before asking questions.",
                session_id=None,
            )

        st = self._get_or_create_session(session_id=session_id, resume_doc_id=latest_doc_id)

        # Re-open collection every request (vectors may be recreated by /analyze).
        self._resume_col = self._get_or_recreate_cosine_collection("resume_chunks")

        # Check if resume collection has any data
        collection_count = self._resume_col.count()
        if collection_count == 0:
            return ChatResponse(
                answer="No resume data available. Please analyze a resume first before asking questions.",
                session_id=st.session_id,
            )
        
        # STEP 1: Embed question (history-aware for follow-ups)
        try:
            retrieval_text = self._history_augmented_query(st, question)
            question_embedding = self._embed_question(retrieval_text)
        except Exception as e:
            return ChatResponse(answer=str(e), session_id=st.session_id)
        
        # STEP 2: Retrieve resume chunks
        try:
            retrieved_chunks, similarities = self._retrieve_resume_chunks(question_embedding)
        except Exception as e:
            return ChatResponse(
                answer=(
                    "Vector retrieval failed. Fix: delete backend/chroma_db and re-run Analyze, or restart backend. "
                    f"Details: {e}"
                ),
                session_id=st.session_id,
            )
        
        # STEP 3: Check relevance
        if not self._check_relevance_with_fallback(question, similarities, retrieved_chunks):
            # Not relevant enough - DO NOT call LLM
            self._append_history(st, role="user", content=question)
            self._append_history(st, role="assistant", content="The resume does not contain information about this.")
            return ChatResponse(answer="The resume does not contain information about this.", session_id=st.session_id)
        
        # STEP 4: Generate answer with LLM using retrieved context
        history = self._history_for_llm(st, max_messages=8)
        answer = self._generate_answer(question, retrieved_chunks, history=history)

        self._append_history(st, role="user", content=question)
        self._append_history(st, role="assistant", content=answer)
        
        return ChatResponse(answer=answer, session_id=st.session_id)


