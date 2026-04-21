"""
src/core/rag_engine.py – PDF-to-JSON RAG pipeline.

Responsibilities:
1. Extract descriptive paragraphs from PDF files (using pdfplumber).
2. Chunk the text with configurable size and overlap.
3. Generate embeddings using sentence-transformers (locally, no API call).
4. Persist a JSON-based vector store to disk.
5. Perform cosine-similarity retrieval for RAG queries.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pdfplumber
from loguru import logger
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.core.config import settings


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single text chunk with its pre-computed embedding."""

    chunk_id: int
    text: str
    source_page: int
    embedding: list[float]


@dataclass
class VectorStore:
    """The full JSON-serialisable vector store structure."""

    source_file: str
    created_at: float
    embedding_model: str
    chunks: list[dict]         # serialised Chunk objects


# ---------------------------------------------------------------------------
# RAG Engine
# ---------------------------------------------------------------------------


class RAGEngine:
    """
    Local RAG engine backed by a JSON flat-file vector store.

    Usage::

        engine = RAGEngine()
        engine.process_pdf("path/to/report.pdf")       # index once
        results = engine.retrieve("Well A production")  # query anytime
    """

    def __init__(self) -> None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self._model: SentenceTransformer = SentenceTransformer(
            settings.embedding_model
        )
        self._store: Optional[VectorStore] = None
        self._embeddings_matrix: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_pdf(self, pdf_path: str) -> None:
        """
        Full pipeline: extract → chunk → embed → persist.

        Args:
            pdf_path: Absolute or relative path to the PDF file.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Extracting text from: {path.name}")
        pages_text = self._extract_text(path)

        logger.info("Chunking extracted text…")
        chunks_text = self._chunk_text(pages_text)

        logger.info(f"Embedding {len(chunks_text)} chunks…")
        embeddings = self._embed_texts([c["text"] for c in chunks_text])

        chunks: list[Chunk] = []
        for idx, (chunk_meta, emb) in enumerate(zip(chunks_text, embeddings)):
            chunks.append(
                Chunk(
                    chunk_id=idx,
                    text=chunk_meta["text"],
                    source_page=chunk_meta["page"],
                    embedding=emb.tolist(),
                )
            )

        store = VectorStore(
            source_file=path.name,
            created_at=time.time(),
            embedding_model=settings.embedding_model,
            chunks=[asdict(c) for c in chunks],
        )
        self._persist(store)
        self._store = store
        self._build_matrix()
        logger.info(
            f"Vector store saved → {settings.vector_store_path} "
            f"({len(chunks)} chunks)"
        )

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[str]:
        """
        Return the top-K most relevant text chunks for *query*.

        Args:
            query:  Natural-language search query.
            top_k:  Number of chunks to return (defaults to settings.top_k_results).

        Returns:
            List of chunk texts ordered by relevance (highest first).
        """
        k = top_k or settings.top_k_results
        self._ensure_loaded()

        if self._store is None or not self._store.chunks:
            return ["No documents indexed yet. Please upload a PDF first."]

        query_emb = self._embed_texts([query])[0].reshape(1, -1)
        scores = cosine_similarity(query_emb, self._embeddings_matrix)[0]
        top_indices = scores.argsort()[::-1][:k]

        results: list[str] = []
        for idx in top_indices:
            chunk = self._store.chunks[int(idx)]
            results.append(
                f"[Page {chunk['source_page']}] {chunk['text']}"
            )
        return results

    def is_ready(self) -> bool:
        """Return True if a vector store is available (in memory or on disk)."""
        return Path(settings.vector_store_path).exists()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_text(self, path: Path) -> list[dict]:
        """
        Extract paragraphs from each PDF page.

        Returns a list of dicts with keys: ``page`` (int), ``text`` (str).
        """
        pages: list[dict] = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                # Split by double-newlines to approximate paragraphs
                paragraphs = re.split(r"\n\s*\n", raw_text.strip())
                for para in paragraphs:
                    cleaned = re.sub(r"\s+", " ", para).strip()
                    if len(cleaned) > 40:  # discard very short fragments
                        pages.append({"page": page_num, "text": cleaned})
        return pages

    def _chunk_text(self, pages: list[dict]) -> list[dict]:
        """
        Slide a fixed-size window over each paragraph's tokens to create chunks.

        Uses character-level splitting for simplicity and speed.
        """
        size = settings.chunk_size
        overlap = settings.chunk_overlap
        chunks: list[dict] = []

        for page_item in pages:
            text = page_item["text"]
            page = page_item["page"]
            start = 0
            while start < len(text):
                end = start + size
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append({"page": page, "text": chunk_text})
                if end >= len(text):
                    break
                start += size - overlap

        return chunks

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Batch-encode *texts* into dense vectors."""
        return self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def _persist(self, store: VectorStore) -> None:
        """Write the vector store to disk as JSON."""
        out_path = Path(settings.vector_store_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(store), f, ensure_ascii=False, indent=2)

    def _load_from_disk(self) -> None:
        """Load an existing vector store from the JSON file."""
        path = Path(settings.vector_store_path)
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self._store = VectorStore(**raw)
        self._build_matrix()
        logger.info(
            f"Loaded vector store from disk: "
            f"{len(self._store.chunks)} chunks — {self._store.source_file}"
        )

    def _ensure_loaded(self) -> None:
        """Lazy-load the vector store from disk if not already in memory."""
        if self._store is None:
            self._load_from_disk()

    def _build_matrix(self) -> None:
        """Pre-build the embedding matrix for fast batch cosine similarity."""
        if self._store and self._store.chunks:
            self._embeddings_matrix = np.array(
                [c["embedding"] for c in self._store.chunks], dtype=np.float32
            )
