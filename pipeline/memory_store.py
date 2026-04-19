from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger
from openai import OpenAI
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

from ZerolanDesktopAssistantCore.config import AppConfig


@dataclass
class MemoryHit:
    text: str
    score: float
    meta: dict[str, Any]


class MilvusMemoryStore:
    def __init__(self, cfg: AppConfig):
        self._cfg = cfg
        self._client = OpenAI(api_key=cfg.openai.api_key, base_url=cfg.openai.base_url)
        self._collection: Collection | None = None

    def start(self) -> None:
        if not self._cfg.milvus.enable:
            return
        connections.connect(host=self._cfg.milvus.host, port=str(self._cfg.milvus.port))
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        name = self._cfg.milvus.collection
        dim = self._cfg.milvus.dim
        if not utility.has_collection(name):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="subject", dtype=DataType.VARCHAR, max_length=256),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
            ]
            schema = CollectionSchema(fields, description="Desktop assistant memory")
            Collection(name, schema)
        col = Collection(name)
        if not col.has_index():
            col.create_index(
                field_name="vector",
                index_params={"index_type": "HNSW", "metric_type": "IP", "params": {"M": 8, "efConstruction": 64}},
            )
        col.load()
        self._collection = col

    def _embed(self, text: str) -> list[float]:
        emb = self._client.embeddings.create(model=self._cfg.milvus.embedding_model, input=text)
        return emb.data[0].embedding

    def add_text(self, text: str, subject: str = "chat") -> None:
        if not self._cfg.milvus.enable:
            return
        if self._collection is None:
            self.start()
        assert self._collection is not None
        vec = self._embed(text)
        self._collection.insert([[text], [subject], [vec]], fields=["text", "subject", "vector"])
        self._collection.flush()

    def search(self, query: str, top_k: int = 3, subject: str | None = None) -> list[MemoryHit]:
        if not self._cfg.milvus.enable:
            return []
        if self._collection is None:
            self.start()
        assert self._collection is not None
        vec = self._embed(query)
        expr = None
        if subject:
            expr = f'subject == "{subject}"'
        try:
            res = self._collection.search(
                data=[vec],
                anns_field="vector",
                param={"metric_type": "IP", "params": {"ef": 64}},
                limit=top_k,
                expr=expr,
                output_fields=["text", "subject"],
            )
        except Exception:
            logger.exception("Milvus search failed")
            return []

        hits: list[MemoryHit] = []
        for hit in res[0]:
            ent = hit.entity
            hits.append(
                MemoryHit(
                    text=ent.get("text", ""),
                    score=float(hit.score),
                    meta={"subject": ent.get("subject", "")},
                )
            )
        return hits

