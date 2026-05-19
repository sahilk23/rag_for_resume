from __future__ import annotations

import json
import hashlib
import os
import re
import statistics
import time
from dataclasses import dataclass
from typing import Any, Literal

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[\t\r]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def _strip_common_prefixes(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    t = re.sub(r"(?i)^\s*(job\s*description\s*[:\-–]\s*)", "", t).strip()
    t = re.sub(r"(?i)^\s*(role\s*[:\-–]\s*)", "", t).strip()
    t = re.sub(r"(?i)^\s*(requirements\s*[:\-–]\s*)", "", t).strip()
    t = re.sub(r"(?i)^\s*(responsibilities\s*[:\-–]\s*)", "", t).strip()
    t = re.sub(r"(?i)^\s*(qualifications\s*[:\-–]\s*)", "", t).strip()

    # If markers appear after a short intro (e.g., "We need... Requirements: ..."), keep the content after the marker.
    m = re.search(r"(?i)\b(requirements|responsibilities|qualifications)\s*[:\-–]", t)
    if m and m.start() <= 60:
        t = t[m.end() :].strip()
    return t


def _skill_key(skill: str) -> str:
    s = (skill or "").strip().lower()
    s = re.sub(r"[\u2010-\u2015]", "-", s)  # normalize hyphens
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,:;|/\\\"'`()[]{}")
    return s


def _acronym(phrase: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", phrase or "")
    if not words:
        return ""
    return "".join(w[0].lower() for w in words if w)


def _truncate_middle(text: str, *, max_chars: int) -> str:
    t = _normalize_whitespace(text or "")
    if len(t) <= max_chars:
        return t
    head = int(max_chars * 0.65)
    tail = max_chars - head
    return (t[:head].rstrip() + "\n\n…\n\n" + t[-tail:].lstrip()).strip()


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def approximate_tokenize(text: str) -> list[str]:
    """Rough tokenization that works without external tokenizers.

    Keeps words and punctuation as separate tokens. Preserves paragraph
    boundaries by emitting "\n\n" tokens.
    """

    text = _normalize_whitespace(text)
    if not text:
        return []

    paragraphs = text.split("\n\n")
    tokens: list[str] = []
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        tokens.extend(re.findall(r"\w+|[^\w\s]", p, flags=re.UNICODE))
        tokens.append("\n\n")
    if tokens and tokens[-1] == "\n\n":
        tokens.pop()
    return tokens


def _detokenize(tokens: list[str]) -> str:
    if not tokens:
        return ""

    out: list[str] = []
    for tok in tokens:
        if tok == "\n\n":
            # Paragraph boundary
            if out and not out[-1].endswith("\n\n"):
                out.append("\n\n")
            continue

        if not out:
            out.append(tok)
            continue

        prev = out[-1]
        if prev.endswith("\n\n"):
            out.append(tok)
            continue

        # Avoid spaces before common punctuation.
        if re.match(r"^[\]\)\}\,\.\;\:\?\!]$", tok):
            out[-1] = prev + tok
            continue

        # Avoid spaces after opening brackets.
        if prev.endswith("(") or prev.endswith("[") or prev.endswith("{"):
            out.append(tok)
            continue

        out.append(" " + tok)

    return _normalize_whitespace("".join(out))


def _infer_section(text: str, *, source: Literal["resume", "jd"]) -> str | None:
    """Best-effort section inference for metadata labeling."""

    if not text:
        return None

    candidates_resume = [
        "summary",
        "objective",
        "experience",
        "work experience",
        "employment",
        "education",
        "skills",
        "projects",
        "certifications",
        "publications",
        "awards",
    ]
    candidates_jd = [
        "responsibilities",
        "requirements",
        "qualifications",
        "preferred qualifications",
        "nice to have",
        "about the role",
        "role",
    ]

    candidates = candidates_resume if source == "resume" else candidates_jd
    pattern = r"(?im)^(?:" + "|".join(re.escape(c) for c in candidates) + r")\b"
    m = re.search(pattern, text)
    if not m:
        return None
    section = m.group(0).strip()
    return section.title()


@dataclass(frozen=True)
class _Chunk:
    text: str
    section: str | None
    chunk_index: int


def chunk_text(
    text: str,
    *,
    source: Literal["resume", "jd"],
    target_tokens: int = 400,
    overlap_tokens: int = 80,
) -> list[_Chunk]:
    """Chunk into ~300-500 token windows with overlap.

    Returns chunk objects with section metadata inferred when possible.
    """

    text = _normalize_whitespace(text)
    if not text:
        return []

    tokens = approximate_tokenize(text)
    if not tokens:
        return []

    chunks: list[_Chunk] = []
    start = 0
    step = max(1, target_tokens - overlap_tokens)
    idx = 0

    while start < len(tokens):
        end = min(len(tokens), start + target_tokens)
        chunk_text_value = _detokenize(tokens[start:end])
        if chunk_text_value:
            chunks.append(
                _Chunk(
                    text=chunk_text_value,
                    section=_infer_section(chunk_text_value, source=source),
                    chunk_index=idx,
                )
            )
            idx += 1
        if end >= len(tokens):
            break
        start += step

    return chunks


@dataclass(frozen=True)
class AnalysisResult:
    match_score: int
    strengths: list[str]
    gaps: list[str]
    key_insights: list[str]


class ResumeAnalysisAgent:
    """Analysis-only agent: chunk, embed, persist, match, and summarize."""

    def __init__(
        self,
        *,
        chroma_path: str,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        groq_model: str = "llama-3.1-8b-instant",
    ) -> None:
        load_dotenv()
        self._chroma_path = chroma_path
        self._embedding_model_name = embedding_model_name
        self._groq_model = os.getenv("GROQ_MODEL", groq_model).strip() or groq_model

        os.makedirs(self._chroma_path, exist_ok=True)

        self._chroma = chromadb.PersistentClient(
            path=self._chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )

        # IMPORTANT: Chroma collections created previously may default to L2 distance.
        # Our RAG flow relies on cosine distance so we can convert distance→similarity.
        # If an existing collection is not configured for cosine, we recreate it.
        self._resume_col = self._get_or_recreate_cosine_collection("resume_chunks")
        self._jd_col = self._get_or_recreate_cosine_collection("jd_chunks")

        self._embedder = None

        self._groq_client = None
        self._groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

        # Track the last analyzed inputs in this running process so we can delete
        # prior vectors when a user changes inputs and clicks Analyze again.
        self._last_resume_doc_id: str | None = None
        self._last_jd_doc_id: str | None = None

        # State persistence for chat functionality
        self._last_analysis_state: dict[str, Any] | None = None

        # Matching threshold (semantic similarity). Requirement: default 0.50.
        self._match_threshold: float = 0.50

        # Chunking configuration (must remain in 300–500 tokens).
        # Using ~320 tends to yield more stable, less "all-or-nothing" scoring on typical JDs.
        self._chunk_target_tokens: int = 320
        self._chunk_overlap_tokens: int = 70

    def _get_or_recreate_cosine_collection(self, name: str):
        """Ensure the collection uses cosine distance.

        If the collection already exists but was created without cosine metadata,
        Chroma will use its default metric (often L2). In that case, recreate it.
        """

        try:
            col = self._chroma.get_collection(name=name)
            meta = col.metadata or {}
            space = meta.get("hnsw:space")
            if space != "cosine":
                # Recreate with cosine metric.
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

    def clear_all_embeddings(self) -> None:
        """Delete ALL existing embeddings from ChromaDB.

        User requirement: when a new resume/JD is analyzed, old embeddings must not remain.
        We implement this by deleting and recreating both collections.
        """

        for name in ("resume_chunks", "jd_chunks"):
            try:
                self._chroma.delete_collection(name=name)
            except Exception:
                pass

        # Recreate collections with cosine space.
        self._resume_col = self._get_or_recreate_cosine_collection("resume_chunks")
        self._jd_col = self._get_or_recreate_cosine_collection("jd_chunks")

        self._last_resume_doc_id = None
        self._last_jd_doc_id = None

    def get_last_resume_doc_id(self) -> str | None:
        state = self._last_analysis_state or {}
        doc_id = state.get("resume_doc_id")
        return str(doc_id) if doc_id else None

    def _delete_doc_vectors(self, *, doc_id: str | None) -> None:
        if not doc_id:
            return
        try:
            self._resume_col.delete(where={"doc_id": doc_id})
        except Exception:
            pass
        try:
            self._jd_col.delete(where={"doc_id": doc_id})
        except Exception:
            pass

    def _start_new_run(self, *, resume_doc_id: str, jd_doc_id: str) -> None:
        # Always delete current doc_id vectors before writing, so we never keep
        # orphaned chunks if chunking output changes (e.g., different tokenization).
        self._delete_doc_vectors(doc_id=resume_doc_id)
        self._delete_doc_vectors(doc_id=jd_doc_id)

        # If inputs changed since last run, delete prior vectors too.
        if self._last_resume_doc_id and self._last_resume_doc_id != resume_doc_id:
            self._delete_doc_vectors(doc_id=self._last_resume_doc_id)
        if self._last_jd_doc_id and self._last_jd_doc_id != jd_doc_id:
            self._delete_doc_vectors(doc_id=self._last_jd_doc_id)

        self._last_resume_doc_id = resume_doc_id
        self._last_jd_doc_id = jd_doc_id

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder

    def _get_groq_client(self):
        if not self._groq_api_key:
            return None
        if self._groq_client is None:
            from groq import Groq

            self._groq_client = Groq(api_key=self._groq_api_key)
        return self._groq_client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embedder = self._get_embedder()
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def _doc_id(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        return digest[:16]

    def _chunk_id(self, *, source: Literal["resume", "jd"], doc_id: str, chunk_index: int) -> str:
        return f"{source}_{doc_id}_{chunk_index:05d}"

    def _persist_chunks(
        self,
        *,
        source: Literal["resume", "jd"],
        doc_id: str,
        chunks: list[_Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError("Embedding count mismatch")

        collection = self._resume_col if source == "resume" else self._jd_col

        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for c in chunks:
            ids.append(self._chunk_id(source=source, doc_id=doc_id, chunk_index=c.chunk_index))
            metadatas.append(
                {
                    "source": source,
                    "doc_id": doc_id,
                    "chunk_index": c.chunk_index,
                    "section": c.section or "",
                    "text_sha": hashlib.sha256(c.text.encode("utf-8", errors="ignore")).hexdigest()[:16],
                }
            )

        # Upsert enables reuse without duplicating vectors across repeated uploads.
        collection.upsert(ids=ids, documents=[c.text for c in chunks], metadatas=metadatas, embeddings=embeddings)

    def _summarize_chunk(self, c: _Chunk, *, max_chars: int = 180) -> str:
        text = _normalize_whitespace(c.text)
        if not text:
            return ""

        # Prefer bullet-ish or sentence-ish first segment.
        parts = re.split(r"(?<=[\.!\?])\s+|\n\s*[-•]\s+", text)
        candidate = (parts[0] if parts else text).strip()

        # If the first fragment is very short, append a bit more.
        if len(candidate) < 60 and len(parts) > 1:
            candidate = (candidate + " " + parts[1].strip()).strip()

        candidate = re.sub(r"\s+", " ", candidate).strip()
        if len(candidate) > max_chars:
            candidate = candidate[: max_chars - 1].rstrip() + "…"

        if c.section:
            return f"{c.section}: {candidate}"
        return candidate

    def _extract_bullets_from_chunk(self, c: _Chunk, *, max_bullets: int = 2) -> list[str]:
        """Convert a JD chunk into short bullet-like statements (no LLM, no skill extraction).

        This is purely extractive formatting so the UI doesn't show entire paragraphs.
        """

        raw = c.text or ""
        raw = _normalize_whitespace(raw)
        if not raw.strip():
            return []

        # Remove common boilerplate prefixes that cause "entire JD" looking bullets.
        raw = _strip_common_prefixes(raw)

        # Prefer newline-separated items.
        # If the extractor produced one long line, also split on common separators.
        rough_lines = re.split(r"\r?\n+|\s+[•\u2022]\s+|\s+\|\s+", raw)
        lines = [ln.strip() for ln in rough_lines if ln and ln.strip()]
        bullets: list[str] = []
        for ln in lines:
            # Strip common bullet prefixes.
            ln = re.sub(r"^\s*(?:[-•*]|\d+\.|\d+\)|\([a-zA-Z]\)|[a-zA-Z]\))\s+", "", ln).strip()
            if not ln:
                continue

            # Strip common prefixes mid-line too.
            ln = _strip_common_prefixes(ln)
            ln = re.sub(r"(?i)^\s*(location\s*[:\-–]\s*)", "", ln).strip()
            ln = re.sub(r"(?i)^\s*(employment\s*type\s*[:\-–]\s*)", "", ln).strip()

            # Skip likely headings.
            if len(ln) <= 35 and (ln.endswith(":") or ln.isupper()):
                continue

            ln = _normalize_whitespace(ln)

            # If the line is a list joined by semicolons, split into separate bullets.
            if ln.count(";") >= 2:
                parts = [p.strip() for p in re.split(r";\s*", ln) if p and p.strip()]
                for p in parts:
                    p = _normalize_whitespace(_strip_common_prefixes(p)).rstrip(";:,")
                    if 18 <= len(p) <= 180:
                        bullets.append(p)
                        if len(bullets) >= max_bullets:
                            return bullets

            # Split "nice to have" marker into its own bullet when present.
            if re.search(r"(?i)\bnice\s*to\s*have\b\s*[:\-–]", ln):
                parts = [p.strip() for p in re.split(r"(?i)\bnice\s*to\s*have\b\s*[:\-–]", ln, maxsplit=1) if p and p.strip()]
                if parts:
                    first = _normalize_whitespace(_strip_common_prefixes(parts[0])).rstrip(";:,")
                    if 18 <= len(first) <= 180:
                        bullets.append(first)
                        if len(bullets) >= max_bullets:
                            return bullets
                if len(parts) == 2:
                    second = _normalize_whitespace("Nice to have: " + parts[1]).rstrip(";:,")
                    if 18 <= len(second) <= 180:
                        bullets.append(second)
                        if len(bullets) >= max_bullets:
                            return bullets

            # If it looks like a dense comma-separated requirement list, split it.
            if 110 <= len(ln) <= 180 and ln.count(",") >= 2:
                parts = [p.strip() for p in re.split(r",\s+|\s+and\s+", ln) if p.strip()]
                for p in parts:
                    p = _normalize_whitespace(p).rstrip(";:,")
                    if 25 <= len(p) <= 180:
                        bullets.append(p)
                        if len(bullets) >= max_bullets:
                            return bullets
                # If we couldn't split into good bullets, fall back to using the original.

            if len(ln) > 180:
                # Try splitting long lines into sentences/clauses.
                parts = [p.strip() for p in re.split(r"(?<=[\.!\?;])\s+|\s+-\s+|\s+—\s+", ln) if p.strip()]
                for p in parts:
                    p = _normalize_whitespace(_strip_common_prefixes(p)).rstrip(";:,")
                    if 25 <= len(p) <= 180:
                        bullets.append(p)
                        if len(bullets) >= max_bullets:
                            return bullets
                # Fallback: truncate.
                bullets.append(ln[:179].rstrip() + "…")
            elif 25 <= len(ln) <= 180:
                bullets.append(ln.rstrip(";:"))
            if len(bullets) >= max_bullets:
                return bullets

        # Fallback: split into 1–2 sentences.
        text = _normalize_whitespace(raw)
        sentences = [s.strip() for s in re.split(r"(?<=[\.!\?])\s+", text) if s.strip()]
        for s in sentences:
            s = _strip_common_prefixes(s)
            if len(s) > 180:
                s = s[:179].rstrip() + "…"
            if 25 <= len(s) <= 180:
                bullets.append(s)
            if len(bullets) >= max_bullets:
                return bullets

        # Final fallback: use chunk summary.
        summary = self._summarize_chunk(c, max_chars=180)
        return [summary] if summary else []

    def _dedupe_limit(self, items: list[str], *, limit: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for it in items:
            key = re.sub(r"\s+", " ", (it or "").strip().lower())
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(it.strip())
            if len(out) >= limit:
                break
        return out

    def _compile_skill_pattern(self, skill: str) -> re.Pattern[str] | None:
        s = (skill or "").strip()
        if not s:
            return None

        # Turn internal whitespace into flexible whitespace.
        parts = [re.escape(p) for p in re.split(r"\s+", s) if p]
        if not parts:
            return None

        body = r"\s+".join(parts)

        # Use word boundaries only when the skill is purely alphanumeric/space.
        if re.fullmatch(r"[A-Za-z0-9 ]+", s):
            body = r"\b" + body + r"\b"

        try:
            return re.compile(body, re.IGNORECASE)
        except re.error:
            return None

    def _extract_skill_phrases_with_groq(self, text: str, *, source: Literal["resume", "jd"]) -> list[str] | None:
        client = self._get_groq_client()
        if client is None:
            return None

        t = _truncate_middle(text, max_chars=8000)
        if not t:
            return []

        prompt = (
            "Extract skills explicitly mentioned in the text. "
            "Skills include: programming languages, frameworks, libraries, cloud/tools, databases, methodologies, "
            "and key soft skills (e.g., communication, stakeholder management) ONLY if explicitly stated. "
            "Do not infer or add skills not present. "
            "Return ONLY valid JSON: {\"skills\": [\"...\", ...]}. "
            "Each skill must be a short phrase (1-4 words). Limit to 30 items.\n\n"
            f"SOURCE: {source}\n"
            f"TEXT:\n{t}\n"
        )

        try:
            resp = client.chat.completions.create(
                model=self._groq_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": "You extract exact skill phrases from text and output strict JSON."},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception:
            return None

        content = (resp.choices[0].message.content or "").strip()
        try:
            payload = json.loads(content)
        except Exception:
            return None

        skills = payload.get("skills")
        if not isinstance(skills, list):
            return None
        cleaned: list[str] = []
        for s in skills:
            ss = str(s).strip()
            if not ss:
                continue
            # keep phrases short to avoid paragraphs
            if len(ss) > 48:
                continue
            # avoid dumping whole sentences
            if ss.count(" ") > 4:
                continue
            cleaned.append(ss)
        return self._dedupe_limit(cleaned, limit=30)

    def _extract_skill_phrases_heuristic(self, text: str) -> list[str]:
        t = _normalize_whitespace(text or "")
        if not t:
            return []

        stop = {
            "and",
            "or",
            "with",
            "in",
            "to",
            "of",
            "for",
            "the",
            "a",
            "an",
            "on",
            "at",
            "as",
            "is",
            "are",
            "be",
            "will",
            "must",
            "should",
            "required",
            "preferred",
            "plus",
            "experience",
            "knowledge",
            "familiar",
            "proficient",
            "ability",
            "strong",
        }

        candidates: list[str] = []

        # Try to harvest list-like segments (skills/tooling) from common patterns.
        for m in re.finditer(
            r"(?i)(?:experience\s+with|proficient\s+in|knowledge\s+of|familiar\s+with|skills\s*[:\-])\s*([^\n\.]{10,220})",
            t,
        ):
            seg = m.group(1)
            candidates.append(seg)

        # Requirement-style sentences often list skills without the patterns above.
        for m in re.finditer(
            r"(?i)(?:require|required|requirements\s+include|must\s+have|should\s+have|need|seeking|looking\s+for|tools\s+include|technologies\s+include)\s*([^\n\.]{10,240})",
            t,
        ):
            candidates.append(m.group(1))

        # Sentence-level scan: if a sentence looks like a requirements list, treat it as a candidate segment.
        for sent in re.split(r"(?<=[\.!\?])\s+", t):
            if not sent or len(sent) < 25:
                continue
            if re.search(r"(?i)\b(require|required|must|should|skills|experience|proficient|knowledge|familiar|tools|technologies)\b", sent):
                candidates.append(sent)

        # Also include short bullet lines.
        for ln in re.split(r"\n+", t):
            if re.match(r"^\s*(?:[-•*]|\d+\.|\d+\))\s+", ln):
                if 8 <= len(ln) <= 180:
                    candidates.append(ln)

        raw_items: list[str] = []
        for seg in candidates:
            seg = re.sub(r"^\s*(?:[-•*]|\d+\.|\d+\))\s+", "", seg).strip()
            for part in re.split(r"[,;/\|]|\s+and\s+", seg):
                p = re.sub(r"\s+", " ", (part or "").strip())
                if p:
                    raw_items.append(p)

        # Add tech-like tokens even when not comma-separated (best-effort).
        tech_tokens: list[str] = []
        tech_tokens.extend(re.findall(r"\b[A-Z]{2,6}\b", t))  # AWS, SQL, NLP
        tech_tokens.extend(re.findall(r"(?<!\w)(?:C\+\+|C#|F#|\.[Nn][Ee][Tt]|Node\.js|Next\.js|React\.js|Vue\.js)(?!\w)", t))
        tech_tokens.extend(re.findall(r"\b[A-Za-z][A-Za-z0-9]+\.[A-Za-z0-9]+\b", t))  # e.g., Node.js, OpenAI API
        for tok in tech_tokens:
            raw_items.append(tok)

        skills: list[str] = []
        for item in raw_items:
            item = re.sub(
                r"(?i)^\s*(?:we\s+)?(?:require|required|requirements\s+include|must\s+have|should\s+have|need|seeking|looking\s+for)\s+",
                "",
                item,
            ).strip()
            # strip trailing descriptors
            item = item.strip(" .,:;|/\\\"'`()[]{}")
            if not item:
                continue
            if len(item) < 2 or len(item) > 48:
                continue
            # reject if it's mostly stopwords
            tokens = [w.lower() for w in re.findall(r"[A-Za-z0-9+#\.\-]+", item) if w]
            if not tokens:
                continue
            if all(tok in stop for tok in tokens):
                continue
            # keep 1-4 token phrases
            if len(tokens) > 5:
                continue
            # filter extremely generic single words
            if len(tokens) == 1 and tokens[0] in stop:
                continue
            skills.append(item)

        # De-dupe and limit.
        return self._dedupe_limit(skills, limit=30)

    def _extract_skill_phrases(self, text: str, *, source: Literal["resume", "jd"]) -> list[str]:
        from_llm = self._extract_skill_phrases_with_groq(text, source=source)
        if from_llm is not None:
            return from_llm
        return self._extract_skill_phrases_heuristic(text)

    def _skills_equivalent(self, a: str, b: str) -> bool:
        ka = _skill_key(a)
        kb = _skill_key(b)
        if not ka or not kb:
            return False
        if ka == kb:
            return True
        if ka in kb or kb in ka:
            return True

        # acronym match for multi-word phrases (e.g., "machine learning" -> "ml")
        aca = _acronym(ka)
        acb = _acronym(kb)
        if aca and (aca == kb or aca == acb):
            return True
        if acb and (acb == ka or acb == aca):
            return True

        # token overlap (Jaccard) for short phrases
        ta = set(re.findall(r"[a-z0-9]+", ka))
        tb = set(re.findall(r"[a-z0-9]+", kb))
        if not ta or not tb:
            return False
        j = len(ta & tb) / float(len(ta | tb))
        return j >= 0.8

    def _best_evidence_snippet(self, *, resume_text: str, pattern: re.Pattern[str], max_chars: int = 160) -> str:
        """Return a short resume snippet containing the pattern, if possible."""

        text = _normalize_whitespace(resume_text or "")
        if not text:
            return ""

        m = pattern.search(text)
        if not m:
            return ""

        # Prefer a sentence boundary around the match.
        dot_start = text.rfind(". ", 0, m.start())
        nl_start = text.rfind("\n", 0, m.start())
        start = 0
        if dot_start != -1:
            start = max(start, dot_start + 2)
        if nl_start != -1:
            start = max(start, nl_start + 1)
        end_dot = text.find(". ", m.end())
        end_nl = text.find("\n", m.end())
        candidates = [c for c in [end_dot, end_nl] if c != -1]
        end = min(candidates) if candidates else len(text)

        snippet = text[start:end].strip().strip("-•* ")
        snippet = re.sub(r"\s+", " ", snippet)
        if len(snippet) > max_chars:
            snippet = snippet[: max_chars - 1].rstrip() + "…"
        return snippet

    def _resume_strengths_and_gaps(self, *, resume_text: str, jd_text: str) -> tuple[list[str], list[str], list[str], list[str]]:
        resume_text_n = _normalize_whitespace(resume_text)
        jd_text_n = _normalize_whitespace(jd_text)

        resume_skills = self._extract_skill_phrases(resume_text_n, source="resume")
        jd_skills = self._extract_skill_phrases(jd_text_n, source="jd")

        matched_skills: list[str] = []
        missing_skills: list[str] = []

        for jd_skill in jd_skills:
            pat = self._compile_skill_pattern(jd_skill)
            in_text = bool(pat and pat.search(resume_text_n))
            if in_text or any(self._skills_equivalent(jd_skill, rs) for rs in resume_skills):
                matched_skills.append(jd_skill)
            else:
                missing_skills.append(jd_skill)

        # Group by evidence snippet to avoid repetitive bullets when multiple skills
        # occur in the same resume line/sentence.
        evidence_map: dict[str, list[str]] = {}
        for skill in matched_skills:
            pat = self._compile_skill_pattern(skill)
            if pat is None:
                continue
            evidence = self._best_evidence_snippet(resume_text=resume_text_n, pattern=pat)
            evidence_map.setdefault(evidence, []).append(skill)

        strengths: list[str] = []
        for evidence, skills in evidence_map.items():
            skills_label = ", ".join(skills)
            if evidence:
                strengths.append(f"{skills_label}: {evidence}")
            else:
                # Keep output clean: list the skill names only.
                strengths.extend(list(skills))

        # Keep output clean: list missing skills only (no extra phrasing).
        gaps = list(missing_skills)

        # Fallbacks if taxonomy finds nothing useful.
        if not strengths:
            # Pull a couple of short resume bullets/sentences.
            chunks = chunk_text(resume_text, source="resume", target_tokens=180, overlap_tokens=30)
            for c in chunks[:3]:
                bullets = self._extract_bullets_from_chunk(c, max_bullets=1)
                for b in bullets:
                    if 25 <= len(b) <= 180:
                        strengths.append(b)
                        if len(strengths) >= 3:
                            break
                if len(strengths) >= 3:
                    break

        return (
            self._dedupe_limit(strengths, limit=10),
            self._dedupe_limit(gaps, limit=10),
            self._dedupe_limit(matched_skills, limit=30),
            self._dedupe_limit(missing_skills, limit=30),
        )

    def _deterministic_insights(
        self,
        *,
        match_score: int,
        matched_skills: list[str],
        missing_skills: list[str],
        strengths: list[str],
        gaps: list[str],
    ) -> list[str]:
        # Key Insights must be a short suitability evaluation derived from JD↔resume comparison.
        # Not a repeat of strengths/gaps, not a skill list, not a paragraph.

        # We primarily key off match_score to keep insights stable even when the
        # lightweight skill taxonomy misses domain-specific terms.
        if match_score >= 75:
            label = "Strong match"
            insights = [
                "Candidate aligns well with the core requirements of the role.",
                "Demonstrates capability to contribute independently after a short onboarding period.",
                "Any remaining gaps appear addressable through brief ramp-up or focused training.",
            ]
        elif match_score >= 45:
            label = "Partial match"
            insights = [
                "Candidate shows solid foundational alignment relevant to the role.",
                "Some expectations are not clearly demonstrated in the resume and should be validated in interview.",
                "Suitable with additional support or targeted upskilling in a few areas.",
            ]
        else:
            label = "Weak match"
            insights = [
                "Candidate does not sufficiently align with the primary requirements for this role.",
                "The experience presented appears oriented toward a different focus than the job description prioritizes.",
                "Significant upskilling would be required to perform effectively in this position.",
            ]

        # Optional first line label improves scanability in the UI.
        return [f"{label}: {insights[0]}", insights[1], insights[2]]

    def _generate_insights_with_groq(
        self,
        *,
        strengths: list[str],
        gaps: list[str],
        match_score: int,
        matched_count: int,
        total_jd_chunks: int,
        similarity_stats: dict[str, float],
    ) -> list[str] | None:
        client = self._get_groq_client()
        if client is None:
            return None

        # Hard limit what is sent to the LLM: only derived summaries + stats.
        strengths_trim = strengths[:8]
        gaps_trim = gaps[:8]

        prompt = (
            "You are an ATS-style evaluation engine. "
            "Generate 3 to 4 concise hiring insights about fit. "
            "Do not mention being an AI. "
            "Return ONLY valid JSON: {\"key_insights\": [\"...\", ...]}.\n\n"
            f"MATCH_SCORE: {match_score}%\n"
            f"MATCHED_JD_CHUNKS: {matched_count}/{total_jd_chunks}\n"
            f"SIMILARITY_STATS: {json.dumps(similarity_stats, ensure_ascii=False)}\n\n"
            f"STRENGTHS (JD summary statements): {json.dumps(strengths_trim, ensure_ascii=False)}\n"
            f"GAPS (JD summary statements): {json.dumps(gaps_trim, ensure_ascii=False)}\n"
        )

        try:
            resp = client.chat.completions.create(
                model=self._groq_model,
                temperature=0.35,
                messages=[
                    {"role": "system", "content": "You write crisp product-grade hiring insights."},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception:
            return None

        content = (resp.choices[0].message.content or "").strip()
        try:
            payload = json.loads(content)
            insights = payload.get("key_insights", [])
            if not isinstance(insights, list):
                return None
            cleaned = [str(i).strip() for i in insights if str(i).strip()]
            return cleaned[:4]
        except Exception:
            return None

    def _fallback_insights(self, *, match_score: int, strengths: list[str], gaps: list[str]) -> list[str]:
        insights: list[str] = []
        if match_score >= 75:
            insights.append("Strong alignment with a majority of job requirements")
        elif match_score >= 45:
            insights.append("Partial alignment; candidate meets some key expectations")
        else:
            insights.append("Low alignment with the current job requirements")

        if gaps:
            insights.append("Primary gaps are concentrated in a few requirement areas")
        if strengths:
            insights.append("Most evidence aligns with the listed strengths")
        insights.append("Validate fit with targeted questions on gaps and recent project impact")
        return insights[:4]

    def _cosine_similarity_from_distance(self, distance: float | None) -> float:
        if distance is None:
            return 0.0
        # With cosine space, Chroma returns cosine distance (0 is identical).
        sim = 1.0 - float(distance)
        if sim < 0.0:
            return 0.0
        if sim > 1.0:
            return 1.0
        return sim

    def _similarity_stats(self, sims: list[float]) -> dict[str, float]:
        if not sims:
            return {"avg": 0.0, "min": 0.0, "max": 0.0}
        return {
            "avg": float(sum(sims) / len(sims)),
            "min": float(min(sims)),
            "max": float(max(sims)),
        }

    def _percentile(self, sims: list[float], pct: float) -> float:
        """Return a percentile in [0, 100] using linear interpolation."""

        if not sims:
            return 0.0
        if pct <= 0:
            return float(min(sims))
        if pct >= 100:
            return float(max(sims))

        xs = sorted(float(x) for x in sims)
        k = (len(xs) - 1) * (pct / 100.0)
        f = int(k)
        c = min(f + 1, len(xs) - 1)
        if f == c:
            return xs[f]
        d0 = xs[f] * (c - k)
        d1 = xs[c] * (k - f)
        return d0 + d1

    def _continuous_match_score(self, *, sims_all: list[float], matched_count: int, total: int) -> int:
        """Convert similarity distribution into a stable 0–100 score.

        Old behavior was matched/total which collapses to 0 or 100 when total is small.
        This score blends coverage with median/average similarity so it remains granular.
        """

        if total <= 0:
            return 0

        coverage = matched_count / float(total)
        avg_sim = float(sum(sims_all) / len(sims_all)) if sims_all else 0.0
        p75_sim = self._percentile(sims_all, 75.0)

        # Blend coverage (threshold-based) with raw similarity stats (continuous).
        # Using raw cosine similarity keeps the score granular even when total chunks is small.
        score = 100.0 * (0.30 * coverage + 0.45 * avg_sim + 0.25 * p75_sim)
        return int(round(_clamp(score, 0.0, 100.0)))

    def analyze(self, *, resume_text: str, jd_text: str) -> AnalysisResult:
        resume_text = _normalize_whitespace(resume_text)
        jd_text = _normalize_whitespace(jd_text)

        if not resume_text:
            raise ValueError("Empty resume text")
        if not jd_text:
            raise ValueError("Empty job description text")

        # Requirement: remove ALL old embeddings whenever new inputs are analyzed.
        self.clear_all_embeddings()

        resume_doc_id = self._doc_id(resume_text)
        jd_doc_id = self._doc_id(jd_text)

        # After a full wipe, start fresh for this run.
        self._start_new_run(resume_doc_id=resume_doc_id, jd_doc_id=jd_doc_id)

        # STEP 2: Chunk (300–500 token)
        resume_chunks = chunk_text(
            resume_text,
            source="resume",
            target_tokens=self._chunk_target_tokens,
            overlap_tokens=self._chunk_overlap_tokens,
        )
        jd_chunks = chunk_text(
            jd_text,
            source="jd",
            target_tokens=self._chunk_target_tokens,
            overlap_tokens=self._chunk_overlap_tokens,
        )

        if not resume_chunks:
            raise ValueError("Failed to chunk resume")
        if not jd_chunks:
            raise ValueError("Failed to chunk job description")

        # STEP 3: Embeddings
        resume_embeddings = self._embed([c.text for c in resume_chunks])
        jd_embeddings = self._embed([c.text for c in jd_chunks])

        # STEP 4: Persist vectors
        self._persist_chunks(source="resume", doc_id=resume_doc_id, chunks=resume_chunks, embeddings=resume_embeddings)
        self._persist_chunks(source="jd", doc_id=jd_doc_id, chunks=jd_chunks, embeddings=jd_embeddings)

        # STEP 5: Semantic matching (per JD chunk) to estimate semantic alignment.
        threshold = self._match_threshold
        sims_all: list[float] = []
        sims_matched: list[float] = []

        for jd_chunk, jd_emb in zip(jd_chunks, jd_embeddings):
            q = self._resume_col.query(
                query_embeddings=[jd_emb],
                n_results=1,
                where={"doc_id": resume_doc_id},
                include=["distances"],
            )

            distance = None
            if q and q.get("distances") and q["distances"] and q["distances"][0]:
                distance = q["distances"][0][0]
            sim = self._cosine_similarity_from_distance(distance)
            sims_all.append(sim)

            if sim >= threshold:
                sims_matched.append(sim)

        total = max(1, len(jd_chunks))
        matched_count = len(sims_matched)
        # Derive strengths/gaps from resume text (skill-based), not from JD text.
        strengths, gaps, matched_skills, missing_skills = self._resume_strengths_and_gaps(
            resume_text=resume_text, jd_text=jd_text
        )

        # Combine semantic alignment with skill coverage for a more "genuine" score.
        avg_sim = float(sum(sims_all) / len(sims_all)) if sims_all else 0.0
        p75_sim = self._percentile(sims_all, 75.0)
        jd_skills = self._extract_skill_phrases(jd_text, source="jd")
        jd_skill_count = max(1, len(set(_skill_key(s) for s in jd_skills if _skill_key(s))))
        matched_skill_count = len(set(_skill_key(s) for s in matched_skills if _skill_key(s)))
        skill_coverage = matched_skill_count / float(jd_skill_count)
        score = 100.0 * (0.45 * avg_sim + 0.20 * p75_sim + 0.35 * skill_coverage)
        match_score = int(round(_clamp(score, 0.0, 100.0)))

        similarity_stats = {
            "all": self._similarity_stats(sims_all),
            "matched": self._similarity_stats(sims_matched),
            "threshold": float(threshold),
            "p50_all": float(self._percentile(sims_all, 50.0)),
            "p75_all": float(self._percentile(sims_all, 75.0)),
        }

        # STEP 8: Key insights (LLM if available, else deterministic fallback)
        insights = self._generate_insights_with_groq(
            strengths=strengths,
            gaps=gaps,
            match_score=match_score,
            matched_count=matched_count,
            total_jd_chunks=total,
            similarity_stats={
                "all": similarity_stats["all"],
                "matched": similarity_stats["matched"],
                "threshold": similarity_stats["threshold"],
                "p50_all": similarity_stats["p50_all"],
                "p75_all": similarity_stats["p75_all"],
            },
        )
        if not insights:
            insights = self._deterministic_insights(
                match_score=match_score,
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                strengths=strengths,
                gaps=gaps,
            )

        result = AnalysisResult(match_score=match_score, strengths=strengths, gaps=gaps, key_insights=insights)

        # Persist analysis state for chat functionality
        self._last_analysis_state = {
            "resume_doc_id": resume_doc_id,
            "jd_doc_id": jd_doc_id,
            "resume_text": resume_text,
            "jd_text": jd_text,
            "analysis_result": result,
            "timestamp": time.time()
        }

        return result
