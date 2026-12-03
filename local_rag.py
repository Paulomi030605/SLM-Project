"""Offline sentence embeddings and persistent Chroma storage."""

from __future__ import annotations

import os
from pathlib import Path

# Chroma's anonymized telemetry is unnecessary for this offline prototype.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent
DEFAULT_EMBEDDING_MODEL = ROOT / "models" / "all-MiniLM-L6-v2"
DEFAULT_CHROMA_PATH = ROOT / "data" / "chroma_db"
COLLECTION_NAME = "defence_documents"


class LocalEmbedder:
    """Sentence Transformers encoder that refuses to download at runtime."""

    def __init__(self, model_path: str | Path = DEFAULT_EMBEDDING_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"Local embedding model not found at {self.model_path}. "
                "See README.md to download it once before running offline."
            )
        self.model = SentenceTransformer(
            str(self.model_path),
            device="cpu",
            local_files_only=True,
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()


class ChromaDocumentStore:
    """Small persistent Chroma collection for uploaded document chunks."""

    def __init__(
        self,
        path: str | Path = DEFAULT_CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
    ):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def count(self) -> int:
        return self.collection.count()

    def has_document(self, doc_id: str) -> bool:
        result = self.collection.get(
            where={"document_id": doc_id},
            limit=1,
            include=["metadatas"],
        )
        return bool(result.get("ids"))

    def add_document(self, chunks: list[dict], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding.")
        if not chunks:
            return 0

        doc_id = chunks[0]["document_id"]
        if any(chunk["document_id"] != doc_id for chunk in chunks):
            raise ValueError("A single add_document call may contain only one PDF.")

        # Replace an earlier copy of the same PDF to keep re-uploads idempotent.
        if self.has_document(doc_id):
            self.collection.delete(where={"document_id": doc_id})

        metadatas = [
            {
                "document_id": chunk["document_id"],
                "document_name": chunk["document_name"],
                "page": int(chunk["page"]),
                "chunk_index": int(chunk["chunk_index"]),
            }
            for chunk in chunks
        ]
        self.collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        count = self.count()
        if count == 0:
            return []
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({
                "text": text,
                "metadata": metadata,
                "similarity": max(-1.0, min(1.0, 1.0 - float(distance))),
            })
        return hits

    def search_phrase(self, phrase: str, limit: int = 100) -> list[dict]:
        """Find indexed chunks containing a phrase, for exact term definitions."""
        phrase = phrase.strip()
        if not phrase or self.count() == 0:
            return []
        result = self.collection.get(
            where_document={"$contains": phrase},
            limit=limit,
            include=["documents", "metadatas"],
        )
        return [
            {"text": text, "metadata": metadata, "similarity": 1.0}
            for text, metadata in zip(
                result.get("documents") or [], result.get("metadatas") or []
            )
        ]

    def list_documents(self) -> list[dict]:
        if self.count() == 0:
            return []
        result = self.collection.get(include=["metadatas"])
        unique = {}
        for metadata in result["metadatas"] or []:
            unique[metadata["document_id"]] = {
                "document_id": metadata["document_id"],
                "document_name": metadata["document_name"],
            }
        return sorted(unique.values(), key=lambda row: row["document_name"].casefold())
