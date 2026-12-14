"""
High-performance multithreaded RAG backend for PrismRAG Studio.

Supports:
- Multithreaded document extraction (PDF page-parallel, DOCX tables+paragraphs, TXT/MD/CSV/JSON)
- Zero-latency local Hybrid Retrieval (BM25 + hashed n-gram TF-IDF cosine in NumPy)
- Optional multithreaded Gemini dense embeddings via pooled httpx REST (no google-genai required)
- Ultra-fast streaming generation via Groq SDK or Gemini REST SSE with retries & fallback
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Generator, Iterable, Optional

import numpy as np

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    import docx  # python-docx
except ImportError:  # pragma: no cover
    docx = None

try:
    from groq import Groq
except ImportError:  # pragma: no cover
    Groq = None


# --------------------------------------------------------------------------
# Constants & Provider Catalog
# --------------------------------------------------------------------------

PROVIDERS = {
    "Groq": {
        "label": "Groq (Ultra-Fast)",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
        ],
        "fast_model": "llama-3.1-8b-instant",
        "key_hint": "gsk_...",
        "key_url": "https://console.groq.com/keys",
    },
    "Gemini": {
        "label": "Google Gemini",
        "models": [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ],
        "fast_model": "gemini-2.5-flash-lite",
        "embed_model": "gemini-embedding-001",
        "key_hint": "AIza...",
        "key_url": "https://aistudio.google.com/apikey",
    },
}

SYSTEM_PROMPT = (
    "You are PrismRAG, a precise document research assistant. "
    "Answer the user's question using ONLY the numbered context passages provided below. "
    "Cite every claim with passage numbers in square brackets like [1] or [1][3]. "
    "If the passages do not contain enough information, clearly state what is missing and do not fabricate facts. "
    "Structure answers cleanly with concise paragraphs, bullet points, or tables when helpful."
)

SUPPORTED_EXTENSIONS = {"pdf", "docx", "txt", "md", "csv", "json", "log"}

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "this", "these", "those",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "can", "could", "should", "would", "do", "does", "did", "not", "no", "yes",
    "about", "into", "over", "after", "before", "between", "such", "than",
})

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|former|latter|same|above|previous|more|elaborate|explain)\b",
    re.IGNORECASE,
)

_BROAD_SUMMARY_RE = re.compile(
    r"\b(summarize|summary|overview|key points|main points|highlights|takeaways|key terms|definitions|conclusions|recommendations|extract key|what is this (?:document|file|paper|report) about)\b",
    re.IGNORECASE,
)


def is_broad_summary_query(query: str) -> bool:
    """Detect broad document-level summary/extraction prompts that need representative sampling."""
    return bool(_BROAD_SUMMARY_RE.search(query or ""))


def sample_representative_hits(
    chunks: list[dict],
    top_k: int = 5,
    allowed_doc_ids: Optional[set[str]] = None,
    existing_indices: Optional[set[int]] = None,
) -> list[SearchHit]:
    """Sample evenly spaced passages across allowed documents for broad summary prompts."""
    existing = existing_indices or set()
    candidates = [
        i for i, c in enumerate(chunks)
        if i not in existing and (allowed_doc_ids is None or c["doc_id"] in allowed_doc_ids)
    ]
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= top_k:
        chosen = candidates
    else:
        step = (len(candidates) - 1) / max(1, top_k - 1)
        chosen = [candidates[round(i * step)] for i in range(top_k)]
    return [
        SearchHit(index=idx, score=0.50, bm25_score=0.0, ngram_score=0.0, dense_score=0.0)
        for idx in chosen
    ]


# --------------------------------------------------------------------------
# Shared Pooled Clients & Caches (Thread-Safe)
# --------------------------------------------------------------------------

_HTTP_LOCK = threading.Lock()
_HTTP_CLIENT = None
_REQ_SESSION = None

_GROQ_LOCK = threading.Lock()
_GROQ_CLIENTS: dict = {}

_EMBED_CACHE_LOCK = threading.Lock()
_EMBED_CACHE: dict[tuple[str, str, str], np.ndarray] = {}
_MAX_EMBED_CACHE = 4096

# Shared thread pool for CPU/IO concurrency
_WORKER_COUNT = min(8, max(4, (os.cpu_count() or 4)))


def get_http_client():
    """Return a shared connection-pooled HTTP client (httpx -> requests -> None)."""
    global _HTTP_CLIENT, _REQ_SESSION
    with _HTTP_LOCK:
        if httpx is not None:
            if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
                _HTTP_CLIENT = httpx.Client(
                    timeout=httpx.Timeout(connect=6.0, read=45.0, write=15.0, pool=5.0),
                    limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
                )
            return _HTTP_CLIENT
        if requests is not None:
            if _REQ_SESSION is None:
                sess = requests.Session()
                adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=32)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                _REQ_SESSION = sess
            return _REQ_SESSION
        return None


def _http_post_json(url: str, headers: dict, payload: dict, timeout: float = 30.0) -> dict:
    """POST JSON via httpx, requests, or stdlib urllib.request (zero required HTTP deps)."""
    client = get_http_client()
    if httpx is not None and client is not None:
        resp = client.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    if requests is not None and client is not None:
        resp = client.post(url, headers=headers, json=payload, timeout=(6.0, timeout))
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {err.code}: {err_body[:300]}") from err


def _http_stream_sse(url: str, headers: dict, payload: dict, timeout: float = 45.0) -> Generator[dict, None, None]:
    """Stream SSE JSON events via httpx, requests, or stdlib urllib.request."""
    client = get_http_client()
    if httpx is not None and client is not None:
        with client.stream("POST", url, headers=headers, json=payload, timeout=timeout) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"HTTP {resp.status_code}: {body[:300]}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw and raw != "[DONE]":
                    yield json.loads(raw)
        return

    if requests is not None and client is not None:
        with client.post(url, headers=headers, json=payload, stream=True, timeout=(6.0, timeout)) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw and raw != "[DONE]":
                    yield json.loads(raw)
        return

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw and raw != "[DONE]":
                    yield json.loads(raw)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {err.code}: {err_body[:300]}") from err


def get_groq_client(api_key: str):
    """Return a cached Groq SDK client if groq is installed, else None (REST fallback is used)."""
    if Groq is None:
        return None
    with _GROQ_LOCK:
        client = _GROQ_CLIENTS.get(api_key)
        if client is None:
            kwargs: dict = {"api_key": api_key, "max_retries": 1}
            if httpx is not None:
                kwargs["timeout"] = httpx.Timeout(connect=5.0, read=40.0, write=15.0, pool=5.0)
            else:
                kwargs["timeout"] = 25.0
            client = Groq(**kwargs)
            _GROQ_CLIENTS[api_key] = client
        return client


def detect_provider_from_key(api_key: str) -> Optional[str]:
    """Auto-detect provider from common API key prefixes."""
    k = (api_key or "").strip()
    if k.startswith("gsk_"):
        return "Groq"
    if k.startswith("AIza"):
        return "Gemini"
    return None


# --------------------------------------------------------------------------
# Multithreaded Document Extraction & Chunking
# --------------------------------------------------------------------------

def _extract_pdf_range(data: bytes, start: int, end: int) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(data))
    out: list[tuple[int, str]] = []
    for idx in range(start, end):
        txt = reader.pages[idx].extract_text() or ""
        out.append((idx + 1, txt))
    return out


def extract_pages(name: str, data: bytes) -> list[tuple[Optional[int], str]]:
    """Extract text pages from PDF, DOCX, or plain text formats using multithreading for large PDFs."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else "txt"
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("PDF support requires the pypdf package.")
        reader = PdfReader(io.BytesIO(data))
        num_pages = len(reader.pages)
        if num_pages == 0:
            return []
        if num_pages <= 8:
            return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]

        # Parallelize page extraction across workers using independent BytesIO readers
        workers = min(6, max(2, num_pages // 4))
        batch_size = math.ceil(num_pages / workers)
        ranges = [(s, min(s + batch_size, num_pages)) for s in range(0, num_pages, batch_size)]
        results: list[tuple[int, str]] = []
        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futures = [pool.submit(_extract_pdf_range, data, s, e) for s, e in ranges]
            for fut in futures:
                results.extend(fut.result())
        results.sort(key=lambda x: x[0])
        return results

    if ext == "docx":
        if docx is None:
            raise RuntimeError("DOCX support requires the python-docx package.")
        d = docx.Document(io.BytesIO(data))
        blocks = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                row_txt = " | ".join(c for c in cells if c)
                if row_txt:
                    blocks.append(row_txt)
        return [(None, "\n\n".join(blocks))]

    # TXT / MD / CSV / JSON / LOG
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("utf-8", errors="replace")
    return [(None, decoded)]


def _units(text: str, size: int) -> Iterable[str]:
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            sent = sent.strip()
            if not sent:
                continue
            while len(sent) > size:
                cut = sent.rfind(" ", 0, size)
                if cut <= size // 3:
                    cut = size
                yield sent[:cut].strip()
                sent = sent[cut:].strip()
            if sent:
                yield sent


def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking with clean word-boundary overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    cur = ""
    for unit in _units(text, size):
        if cur and len(cur) + len(unit) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]
            cur = (tail + " " + unit).strip() if tail else unit
        else:
            cur = f"{cur}\n\n{unit}" if cur else unit
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


@dataclass
class IngestFileResult:
    name: str
    doc_id: str
    status: str  # "indexed" | "duplicate" | "empty" | "error"
    pages: int = 0
    passages: int = 0
    chars: int = 0
    elapsed_ms: float = 0.0
    message: str = ""
    chunks: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.chunks is None:
            self.chunks = []


def _process_single_file(
    name: str,
    data: bytes,
    existing_doc_ids: set[str],
    chunk_size: int,
    overlap: int,
) -> IngestFileResult:
    t0 = time.perf_counter()
    doc_id = hashlib.sha1(data).hexdigest()[:12]
    if doc_id in existing_doc_ids:
        return IngestFileResult(
            name=name, doc_id=doc_id, status="duplicate",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            message="Already in library",
        )
    try:
        pages = extract_pages(name, data)
    except Exception as exc:  # noqa: BLE001
        return IngestFileResult(
            name=name, doc_id=doc_id, status="error",
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            message=str(exc),
        )

    chunks: list[dict] = []
    total_chars = 0
    for page_num, page_text in pages:
        for piece in split_text(page_text, chunk_size, overlap):
            total_chars += len(piece)
            chunks.append({
                "doc_id": doc_id,
                "doc": name,
                "page": page_num,
                "text": piece,
            })

    if not chunks:
        return IngestFileResult(
            name=name, doc_id=doc_id, status="empty", pages=len(pages),
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            message="No extractable text (scanned PDFs need OCR first)",
        )

    return IngestFileResult(
        name=name,
        doc_id=doc_id,
        status="indexed",
        pages=len(pages),
        passages=len(chunks),
        chars=total_chars,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        message=f"{len(chunks)} passages",
        chunks=chunks,
    )


def ingest_files_parallel(
    files_payload: list[tuple[str, bytes]],
    existing_doc_ids: set[str],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> tuple[list[IngestFileResult], float]:
    """Extract and chunk multiple uploaded files concurrently using a thread pool."""
    t0 = time.perf_counter()
    if not files_payload:
        return [], 0.0

    # Deduplicate files within the same batch by content hash while preserving order
    seen_batch: set[str] = set()
    unique_payload: list[tuple[int, str, bytes]] = []
    ordered_results: dict[int, IngestFileResult] = {}

    for idx, (name, data) in enumerate(files_payload):
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        if doc_id in seen_batch:
            ordered_results[idx] = IngestFileResult(
                name=name, doc_id=doc_id, status="duplicate", message="Duplicate in upload batch"
            )
            continue
        seen_batch.add(doc_id)
        unique_payload.append((idx, name, data))

    workers = min(_WORKER_COUNT, max(1, len(unique_payload)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_process_single_file, name, data, existing_doc_ids, chunk_size, overlap): idx
            for idx, name, data in unique_payload
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            ordered_results[idx] = fut.result()

    results = [ordered_results[i] for i in range(len(files_payload))]
    total_ms = (time.perf_counter() - t0) * 1000
    return results, total_ms


# --------------------------------------------------------------------------
# Lightning-Fast Hybrid Search Engine (BM25 + Hashed N-Gram Vector + Optional Dense)
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_NGRAM_DIM = 512


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        if filtered:
            return filtered
    return tokens


def _hash_ngram_vector(text: str) -> np.ndarray:
    """Compute a normalized 512-dim signed feature-hashing vector over word + char-3/4-grams."""
    vec = np.zeros(_NGRAM_DIM, dtype=np.float32)
    norm_text = " ".join(tokenize(text, drop_stopwords=False))
    if not norm_text:
        return vec

    counts: Counter[str] = Counter()
    words = norm_text.split()
    for w in words:
        counts[f"w:{w}"] += 2
        if len(w) >= 3:
            for i in range(len(w) - 2):
                counts[f"c3:{w[i:i+3]}"] += 1
        if len(w) >= 4:
            for i in range(len(w) - 3):
                counts[f"c4:{w[i:i+4]}"] += 1
    for i in range(len(words) - 1):
        counts[f"bg:{words[i]}_{words[i+1]}"] += 2

    for feat, tf in counts.items():
        # Deterministic fast hash
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "little")
        bucket = h & (_NGRAM_DIM - 1)
        sign = 1.0 if ((h >> 9) & 1) else -1.0
        vec[bucket] += sign * (1.0 + math.log(tf))

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


@dataclass
class SearchHit:
    index: int
    score: float
    bm25_score: float
    ngram_score: float
    dense_score: float


class HybridIndex:
    """Thread-safe in-memory BM25 + N-gram TF-IDF + optional dense embedding index."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.num_docs: int = 0
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        self.doc_len: np.ndarray = np.empty(0, dtype=np.float32)
        self.avgdl: float = 1.0
        self.ngram_mat: Optional[np.ndarray] = None
        self.dense_mat: Optional[np.ndarray] = None
        self.texts_lower: list[str] = []
        self.doc_ids: list[str] = []

    def build(self, chunks: list[dict], dense_emb: Optional[np.ndarray] = None) -> float:
        t0 = time.perf_counter()
        n = len(chunks)
        if n == 0:
            with self._lock:
                self.num_docs = 0
                self.postings = {}
                self.idf = {}
                self.doc_len = np.empty(0, dtype=np.float32)
                self.avgdl = 1.0
                self.ngram_mat = None
                self.dense_mat = None
                self.texts_lower = []
                self.doc_ids = []
            return 0.0

        texts = [c["text"] for c in chunks]
        texts_lower = [t.lower() for t in texts]
        doc_ids = [c["doc_id"] for c in chunks]

        # Build n-gram matrix in parallel for larger corpora
        if n >= 64:
            ngram_rows: list[Optional[np.ndarray]] = [None] * n
            with ThreadPoolExecutor(max_workers=min(_WORKER_COUNT, 4)) as pool:
                for idx, vec in zip(range(n), pool.map(_hash_ngram_vector, texts, chunksize=16)):
                    ngram_rows[idx] = vec
            ngram_mat = np.vstack(ngram_rows)  # type: ignore[arg-type]
        else:
            ngram_mat = np.vstack([_hash_ngram_vector(t) for t in texts])

        # Build BM25 inverted index
        df_counts: Counter[str] = Counter()
        doc_tf_map: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(n, dtype=np.float32)

        for idx, txt in enumerate(texts):
            toks = tokenize(txt, drop_stopwords=True)
            lengths[idx] = float(max(1, len(toks)))
            tf = Counter(toks)
            for term, freq in tf.items():
                df_counts[term] += 1
                doc_tf_map[term].append((idx, freq))

        avgdl = float(lengths.mean()) if n > 0 else 1.0
        idf: dict[str, float] = {}
        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, pairs in doc_tf_map.items():
            df = df_counts[term]
            idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            d_arr = np.array([p[0] for p in pairs], dtype=np.int32)
            f_arr = np.array([p[1] for p in pairs], dtype=np.float32)
            postings[term] = (d_arr, f_arr)

        with self._lock:
            self.num_docs = n
            self.postings = postings
            self.idf = idf
            self.doc_len = lengths
            self.avgdl = max(1.0, avgdl)
            self.ngram_mat = ngram_mat
            self.dense_mat = dense_emb
            self.texts_lower = texts_lower
            self.doc_ids = doc_ids

        return (time.perf_counter() - t0) * 1000

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.12,
        query_emb: Optional[np.ndarray] = None,
        allowed_doc_ids: Optional[set[str]] = None,
    ) -> list[SearchHit]:
        with self._lock:
            n = self.num_docs
            if n == 0:
                return []

            q_tokens = tokenize(query, drop_stopwords=True)
            if not q_tokens:
                q_tokens = tokenize(query, drop_stopwords=False)

            # 1. BM25 scores
            k1 = 1.5
            b = 0.75
            bm25_raw = np.zeros(n, dtype=np.float32)
            unique_q = set(q_tokens)
            for term in unique_q:
                if term not in self.postings:
                    continue
                d_arr, f_arr = self.postings[term]
                idf_val = self.idf[term]
                dl_slice = self.doc_len[d_arr]
                denom = f_arr + k1 * (1.0 - b + b * (dl_slice / self.avgdl))
                bm25_raw[d_arr] += idf_val * (f_arr * (k1 + 1.0)) / np.maximum(denom, 1e-6)

            # Normalize BM25 to [0, 1] relative to query theoretical max + saturation
            q_max_idf = sum(self.idf.get(t, 1.0) for t in unique_q) * (k1 + 1.0) * 0.45
            bm25_scale = max(2.2, q_max_idf)
            bm25_norm = np.clip(bm25_raw / (bm25_raw + bm25_scale * 0.55), 0.0, 1.0)

            # 2. Hashed n-gram cosine similarity
            if self.ngram_mat is not None:
                q_ng = _hash_ngram_vector(query)
                ngram_raw = np.clip(self.ngram_mat @ q_ng, 0.0, 1.0)
            else:
                ngram_raw = np.zeros(n, dtype=np.float32)

            # 3. Exact phrase / multi-token boost
            q_clean = " ".join(q_tokens)
            phrase_boost = np.zeros(n, dtype=np.float32)
            if len(q_clean) >= 5:
                for i, tl in enumerate(self.texts_lower):
                    if q_clean in tl:
                        phrase_boost[i] = 0.14

            # 4. Dense semantic score (when available)
            has_dense = (
                query_emb is not None
                and self.dense_mat is not None
                and self.dense_mat.shape[0] == n
            )
            if has_dense:
                dense_raw = np.clip(self.dense_mat @ query_emb, 0.0, 1.0)  # type: ignore[operator]
                combined = 0.55 * dense_raw + 0.30 * bm25_norm + 0.15 * ngram_raw + phrase_boost
            else:
                dense_raw = np.zeros(n, dtype=np.float32)
                combined = 0.62 * bm25_norm + 0.38 * ngram_raw + phrase_boost

            combined = np.clip(combined, 0.0, 1.0)

            # Optional document filter
            if allowed_doc_ids is not None:
                mask = np.array([did in allowed_doc_ids for did in self.doc_ids], dtype=bool)
                combined = np.where(mask, combined, -1.0)

            order = np.argsort(-combined)[:top_k]
            hits: list[SearchHit] = []
            for idx in order:
                sc = float(combined[idx])
                if sc < min_score or sc < 0:
                    continue
                hits.append(
                    SearchHit(
                        index=int(idx),
                        score=sc,
                        bm25_score=float(bm25_norm[idx]),
                        ngram_score=float(ngram_raw[idx]),
                        dense_score=float(dense_raw[idx]),
                    )
                )
            return hits


def highlight_passage_html(text: str, query: str, max_chars: int = 850) -> str:
    """Escape passage text and highlight query tokens cleanly for HTML display."""
    snippet = text[:max_chars]
    suffix = "..." if len(text) > max_chars else ""
    tokens = sorted({t for t in tokenize(query, drop_stopwords=True) if len(t) >= 2}, key=len, reverse=True)
    escaped = html.escape(snippet).replace("\n", " ")
    if not tokens:
        return escaped + suffix

    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in tokens[:12]) + r")\b", re.IGNORECASE)
    highlighted = pattern.sub(r'<mark class="fo-hl">\1</mark>', escaped)
    return highlighted + suffix


# --------------------------------------------------------------------------
# Retry, Error Explanation, and Gemini / Groq API Clients
# --------------------------------------------------------------------------

def with_retry(fn, tries: int = 3):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            transient = any(
                k in msg
                for k in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timed out", "Timeout")
            )
            if attempt == tries - 1 or not transient:
                raise
            delay = (0.7 * (2 ** attempt)) + random.uniform(0.05, 0.35)
            time.sleep(delay)


def explain_error(exc: Exception, provider: str = "") -> str:
    m = str(exc)
    low = m.lower()
    if any(k in m for k in ("401", "403", "API_KEY_INVALID", "invalid_api_key")) or "api key" in low:
        return f"Authentication failed for {provider or 'the provider'}. Verify your API key in the sidebar."
    if "429" in m or "RESOURCE_EXHAUSTED" in m or "rate_limit" in low:
        return "Rate limit or quota reached. Wait a few seconds and retry, or switch to a faster model (e.g. llama-3.1-8b-instant / gemini-2.5-flash-lite)."
    if "404" in m or "NOT_FOUND" in m or "model_not_found" in low:
        return "Model not found or unavailable for this API key. Pick another model from the dropdown."
    if "timeout" in low or "timed out" in low or "connect" in low:
        return "Network timeout while contacting the AI provider. Check your internet connection and try again."
    return f"Request error: {m[:260]}"


def _embed_single_batch_gemini(
    api_key: str,
    model: str,
    texts: list[str],
    task_type: str,
) -> np.ndarray:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
            }
            for t in texts
        ]
    }
    data = with_retry(lambda: _http_post_json(url, headers, payload, timeout=30.0))
    vecs = [e["values"] for e in data["embeddings"]]
    arr = np.array(vecs, dtype=np.float32)
    arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
    return arr


def embed_texts_gemini_parallel(
    api_key: str,
    model: str,
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 80,
) -> np.ndarray:
    """Embed texts concurrently using thread pool + content-hash cache."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    results: list[Optional[np.ndarray]] = [None] * len(texts)
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    missing_hashes: list[str] = []

    with _EMBED_CACHE_LOCK:
        for i, txt in enumerate(texts):
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            cached = _EMBED_CACHE.get((model, task_type, h))
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)
                missing_texts.append(txt)
                missing_hashes.append(h)

    if missing_texts:
        batches = [
            (
                missing_indices[s:s + batch_size],
                missing_texts[s:s + batch_size],
                missing_hashes[s:s + batch_size],
            )
            for s in range(0, len(missing_texts), batch_size)
        ]
        workers = min(4, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_embed_single_batch_gemini, api_key, model, b_texts, task_type): (b_idx, b_hashes)
                for b_idx, b_texts, b_hashes in batches
            }
            for fut in as_completed(future_map):
                b_idx, b_hashes = future_map[fut]
                arr = fut.result()
                with _EMBED_CACHE_LOCK:
                    if len(_EMBED_CACHE) > _MAX_EMBED_CACHE:
                        _EMBED_CACHE.clear()
                    for pos, orig_idx in enumerate(b_idx):
                        vec = arr[pos]
                        results[orig_idx] = vec
                        _EMBED_CACHE[(model, task_type, b_hashes[pos])] = vec

    return np.vstack(results)  # type: ignore[arg-type]


def test_provider_connection(provider: str, api_key: str, model: str) -> tuple[bool, float, str]:
    """Quick connectivity & credential check."""
    t0 = time.perf_counter()
    try:
        if provider == "Groq":
            client = get_groq_client(api_key)
            if client is not None:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with OK"}],
                    max_tokens=5,
                    temperature=0.0,
                )
                _ = resp.choices[0].message.content
            else:
                _http_post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": "Reply with OK"}],
                        "max_tokens": 5,
                        "temperature": 0.0,
                    },
                    timeout=15.0,
                )
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
            payload = {
                "contents": [{"role": "user", "parts": [{"text": "Reply with OK"}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 5},
            }
            _http_post_json(url, headers, payload, timeout=15.0)
        ms = (time.perf_counter() - t0) * 1000
        return True, ms, f"Connected to {provider} ({model}) in {ms:.0f} ms"
    except Exception as exc:  # noqa: BLE001
        ms = (time.perf_counter() - t0) * 1000
        return False, ms, explain_error(exc, provider)


def needs_followup_rewrite(question: str, history: list[dict]) -> bool:
    """Fast heuristic: skip extra LLM call when question is already self-contained."""
    if not history:
        return False
    q = question.strip()
    if len(q.split()) <= 5:
        return True
    return bool(_FOLLOWUP_RE.search(q))


def rewrite_followup_query(
    provider: str,
    api_key: str,
    model: str,
    history: list[dict],
    question: str,
) -> str:
    """Rewrite a context-dependent follow-up into a standalone search query using the fastest model."""
    if not needs_followup_rewrite(question, history):
        return question

    convo = "\n".join(f"{m['role']}: {m['content'][:450]}" for m in history[-4:])
    prompt = (
        "Rewrite the final question into a concise standalone search query without pronouns. "
        "Return ONLY the rewritten query.\n\n"
        f"Conversation:\n{convo}\n\nFinal question: {question}\n\nStandalone query:"
    )
    fast_model = PROVIDERS[provider]["fast_model"] if provider in PROVIDERS else model
    try:
        if provider == "Groq":
            client = get_groq_client(api_key)
            if client is not None:
                r = client.chat.completions.create(
                    model=fast_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=64,
                    timeout=5.0,
                )
                out = (r.choices[0].message.content or "").strip()
            else:
                data = _http_post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    {
                        "model": fast_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 64,
                    },
                    timeout=5.0,
                )
                out = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            return out or question

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{fast_model}:generateContent"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 64},
        }
        data = _http_post_json(url, headers, payload, timeout=5.0)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        out = "".join(p.get("text", "") for p in parts).strip()
        return out or question
    except Exception:  # noqa: BLE001
        return question


def _build_rag_contents(question: str, passages: list[dict], history: list[dict]) -> str:
    ctx = "\n\n".join(
        f"[{n}] ({c['doc']}{', page ' + str(c['page']) if c.get('page') else ''})\n{c['text']}"
        for n, c in enumerate(passages, 1)
    )
    convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:700]}" for m in history[-6:]) or "(none)"
    return f"Context passages:\n{ctx}\n\nRecent conversation:\n{convo}\n\nQuestion: {question}"


def _clean_think_stream(chunks: Iterable[str]) -> Generator[str, None, None]:
    """Strip <think>...</think> reasoning tags if a reasoning model emits them."""
    buf = ""
    in_think = False
    for text in chunks:
        if not text:
            continue
        buf += text
        while buf:
            if not in_think:
                idx = buf.find("<think>")
                if idx == -1:
                    # Keep short suffix in case '<think>' splits across chunks
                    safe = max(0, len(buf) - 7)
                    if safe > 0:
                        yield buf[:safe]
                        buf = buf[safe:]
                    break
                if idx > 0:
                    yield buf[:idx]
                buf = buf[idx + 7:]
                in_think = True
            else:
                end_idx = buf.find("</think>")
                if end_idx == -1:
                    if len(buf) > 8:
                        buf = buf[-8:]
                    break
                buf = buf[end_idx + 8:].lstrip("\n")
                in_think = False
    if buf and not in_think:
        yield buf


def _stream_groq(api_key: str, model: str, contents: str, temperature: float) -> Generator[str, None, None]:
    client = get_groq_client(api_key)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": contents},
    ]
    groq_url = "https://api.groq.com/openai/v1/chat/completions"
    groq_headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _raw_iter():
        if client is not None:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta
        else:
            for obj in _http_stream_sse(
                groq_url,
                groq_headers,
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": 2048,
                    "stream": True,
                },
            ):
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}).get("content") if choices else None
                if delta:
                    yield delta

    yielded = False
    try:
        for token in _clean_think_stream(_raw_iter()):
            yielded = True
            yield token
        if not yielded:
            raise RuntimeError("Empty stream response")
    except Exception:
        if yielded:
            raise
        # Reliable non-streaming fallback if stream failed before outputting
        if client is not None:
            resp = with_retry(
                lambda: client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2048,
                    stream=False,
                )
            )
            txt = resp.choices[0].message.content or ""
        else:
            data = with_retry(
                lambda: _http_post_json(
                    groq_url,
                    groq_headers,
                    {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": 2048,
                        "stream": False,
                    },
                    timeout=45.0,
                )
            )
            txt = data.get("choices", [{}])[0].get("message", {}).get("content") or ""
        txt = re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.DOTALL)
        if txt:
            yield txt


def _stream_gemini(api_key: str, model: str, contents: str, temperature: float) -> Generator[str, None, None]:
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": contents}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 2048},
    }
    sse_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    yielded = False
    try:
        for obj in _http_stream_sse(sse_url, headers, payload, timeout=45.0):
            cands = obj.get("candidates") or []
            if not cands:
                continue
            parts = cands[0].get("content", {}).get("parts", [])
            for part in parts:
                txt = part.get("text")
                if txt:
                    yielded = True
                    yield txt
    except Exception:
        if yielded:
            raise
        # Non-streaming fallback if initial stream connection dropped or SSE blocked
        sync_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        data = with_retry(lambda: _http_post_json(sync_url, headers, payload, timeout=45.0))
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        txt = "".join(p.get("text", "") for p in parts)
        if txt:
            yield txt


def stream_rag_answer(
    provider: str,
    api_key: str,
    model: str,
    question: str,
    passages: list[dict],
    history: list[dict],
    temperature: float = 0.2,
) -> Generator[str, None, None]:
    """Stream a grounded answer from Groq or Gemini with retry and fallback."""
    contents = _build_rag_contents(question, passages, history)
    if provider == "Groq":
        yield from _stream_groq(api_key, model, contents, temperature)
    else:
        yield from _stream_gemini(api_key, model, contents, temperature)
