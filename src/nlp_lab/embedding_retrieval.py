"""Recuperação semântica local opcional com embeddings ONNX via FastEmbed."""
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from nlp_lab.config import KNOWLEDGE_PATH

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingKnowledgeRetriever:
    """Versão experimental para comparar com TF-IDF; baixa os pesos na primeira execução."""

    def __init__(self, path: Path = KNOWLEDGE_PATH, model_name: str = DEFAULT_EMBEDDING_MODEL,
                 threshold: float = 0.30, model: Any = None):
        self.documents = json.loads(path.read_text(encoding="utf-8"))
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError("Instale a dependência opcional: pip install -e '.[embeddings]'") from exc
            model = TextEmbedding(model_name=model_name)
        self.model, self.model_name, self.threshold = model, model_name, threshold
        texts = [f"{doc['title']}. {doc['text']}" for doc in self.documents]
        self.document_embeddings = np.asarray(list(self.model.embed(texts)), dtype=np.float32)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_embedding = np.asarray(list(self.model.query_embed(query)), dtype=np.float32)
        scores = cosine_similarity(query_embedding, self.document_embeddings)[0]
        indices = scores.argsort()[::-1][:top_k]
        return [{**self.documents[i], "score": float(scores[i])} for i in indices
                if scores[i] >= self.threshold]

    def answer(self, query: str) -> dict:
        hits = self.search(query)
        if not hits:
            return {"answer": "Não encontrei informação suficiente na base demonstrativa.",
                    "sources": [], "evidence_found": False}
        cited = hits[0]
        return {"answer": cited["text"], "sources": [cited["id"]],
                "evidence_found": True, "retrieval_score": cited["score"]}
