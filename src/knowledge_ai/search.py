"""Finds passages by exact words, by meaning, or by both."""

import json
import re
import sqlite3
import threading
from pathlib import Path

import numpy as np

from .config import Settings, cost_usd
from .passages import Passage

DIMENSIONS = 512
STOPWORDS = set(
    "a an and are as at be by can do does for from get have how i if in is it me my of on or our "
    "should that the their there they this to was we what when where which who will with would you "
    "your".split()
)


class Embedder:
    def __init__(self, client, settings: Settings):
        self.client, self.model = client, settings.embedding_model
        self.cost = 0.0

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for start in range(0, len(texts), 64):
            response = self.client.embeddings.create(
                model=self.model, input=texts[start : start + 64], dimensions=DIMENSIONS
            )
            self.cost += cost_usd(self.model, response.usage.prompt_tokens)
            rows += [item.embedding for item in response.data]
        return normalise(np.array(rows, dtype=np.float32))


def normalise(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-9)


def save_index(folder: Path, passages: list[Passage], vectors: np.ndarray) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "passages.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for passage in passages:
            file.write(json.dumps(passage.to_dict(), ensure_ascii=False) + "\n")
    np.save(folder / "vectors.npy", vectors.astype(np.float16))


class SearchIndex:
    """Small enough to live in memory, so no database server is needed."""

    def __init__(self, passages: list[Passage], vectors: np.ndarray, embedder):
        if len(passages) != len(vectors):
            raise ValueError("The index is damaged: passages and vectors do not match.")
        self.passages, self.embedder = passages, embedder
        self.vectors = normalise(vectors.astype(np.float32))
        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE p USING fts5(trail, text, tokenize='porter')")
        self._db.executemany(
            "INSERT INTO p (rowid, trail, text) VALUES (?, ?, ?)",
            [(i, passage.trail, passage.text) for i, passage in enumerate(passages)],
        )

    @classmethod
    def load(cls, folder: Path, embedder) -> "SearchIndex":
        lines = (folder / "passages.jsonl").read_text(encoding="utf-8").splitlines()
        vectors = np.load(folder / "vectors.npy")
        return cls([Passage(**json.loads(line)) for line in lines], vectors, embedder)

    def by_words(self, question: str, limit: int = 20) -> list[int]:
        words = [w for w in re.findall(r"\w+", question.lower()) if w not in STOPWORDS]
        if not words:
            return []
        # Quoting each word stops characters in a question being read as search commands.
        query = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
        with self._lock:
            rows = self._db.execute(
                "SELECT rowid FROM p WHERE p MATCH ? ORDER BY bm25(p, 2.0, 1.0) LIMIT ?",
                (query, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def by_meaning(self, question: str, limit: int = 20) -> list[int]:
        scores = self.vectors @ self.embedder.embed([question])[0]
        return np.argsort(-scores)[:limit].tolist()

    def by_both(self, question: str, limit: int = 20) -> list[int]:
        return combine([self.by_words(question, 40), self.by_meaning(question, 40)])[:limit]


def combine(rankings: list[list[int]], constant: int = 60) -> list[int]:
    """Reciprocal rank fusion: passages ranked well by several searches rise to the top."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=lambda item: -scores[item])
