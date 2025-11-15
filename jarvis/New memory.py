# path: jarvis/memory.py
"""
Fast, local memory for Jarvis: Profile (SQLite), Episodic (Chroma), Docs (Chroma).
- Profile = facts about the user; instant KV + embedding search.
- Episodic = sparse, summarized events with recency-aware retrieval.
- Docs = your RAG collection (files you ingest).
"""

from __future__ import annotations
import sqlite3
import time
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEM_DIR = DATA_DIR / "memory"
MEM_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Utils ----------
def now() -> float:
    return time.time()

def cosine(a: List[float], b: List[float]) -> float:
    # sentence-transformers normalize_embeddings=True -> unit vectors, dot == cosine
    return float(sum(x * y for x, y in zip(a, b)))

def recency_boost(ts: float, half_life_days: float = 14.0) -> float:
    """Exponential decay mapped to [0,1]; newer memories rank higher."""
    age_days = max(0.0, (now() - ts) / 86400.0)
    return 2 ** (-age_days / half_life_days)

def norm_key(s: str) -> str:
    return " ".join(s.strip().lower().split())

# ---------- Embedder with LRU ----------
class LRUCache:
    def __init__(self, cap: int = 512):
        self.cap = cap
        self._d: Dict[str, Tuple[List[float], float]] = {}

    def get(self, k: str) -> Optional[List[float]]:
        v = self._d.get(k)
        if not v:
            return None
        emb, _ = v
        self._d[k] = (emb, now())
        return emb

    def put(self, k: str, emb: List[float]):
        self._d[k] = (emb, now())
        if len(self._d) > self.cap:
            # evict oldest
            oldest = min(self._d.items(), key=lambda kv: kv[1][1])[0]
            self._d.pop(oldest, None)

class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.cache = LRUCache(512)

    def encode(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def encode_cached(self, text: str) -> List[float]:
        text = text.strip()
        c = self.cache.get(text)
        if c is not None:
            return c
        emb = self.encode([text])[0]
        self.cache.put(text, emb)
        return emb

# ---------- Profile (facts) ----------
class ProfileStore:
    """Fast SQLite facts with embeddings for fuzzy lookup and instant updates."""
    def __init__(self, db_path: Path, embedder: Embedder):
        self.embedder = embedder
        self.conn = sqlite3.connect(str(db_path))
        self._init()

    def _init(self):
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS facts(
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL,
          updated REAL NOT NULL,
          embedding BLOB
        )""")
        self.conn.commit()

    def upsert_fact(self, key: str, value: str):
        k = norm_key(key)
        emb = self.embedder.encode_cached(f"{k}: {value}")
        cur = self.conn.cursor()
        cur.execute("SELECT value, embedding FROM facts WHERE key=?", (k,))
        row = cur.fetchone()
        if row:
            old_v = row[0]
            if norm_key(old_v) != norm_key(value):
                cur.execute(
                    "UPDATE facts SET value=?, updated=?, embedding=? WHERE key=?",
                    (value, now(), pickle.dumps(emb), k),
                )
        else:
            cur.execute(
                "INSERT INTO facts(key,value,updated,embedding) VALUES(?,?,?,?)",
                (k, value, now(), pickle.dumps(emb)),
            )
        self.conn.commit()

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        q_emb = self.embedder.encode_cached(query)
        cur = self.conn.cursor()
        cur.execute("SELECT key, value, updated, embedding FROM facts")
        scores: List[Tuple[str, str, float]] = []
        for key, value, updated, emb_blob in cur.fetchall():
            if not emb_blob:
                continue
            emb = pickle.loads(emb_blob)
            sim = cosine(q_emb, emb)
            score = 0.9 * sim + 0.1 * recency_boost(updated)
            scores.append((key, value, score))
        scores.sort(key=lambda x: x[2], reverse=True)
        return scores[:top_k]

# ---------- Chroma wrappers ----------
class ChromaStore:
    def __init__(self, collection: str, embedder: Embedder):
        self.embedder = embedder
        self.client = chromadb.Client(ChromaSettings(
            persist_directory=str(MEM_DIR),
            anonymized_telemetry=False
        ))
        try:
            self.col = self.client.get_collection(collection)
        except Exception:
            self.col = self.client.create_collection(collection)

    def add(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None):
        embs = self.embedder.encode(documents)
        if ids is None:
            ids = [f"{int(now()*1000)}-{i}" for i in range(len(documents))]
        self.col.add(documents=documents, embeddings=embs, metadatas=metadatas, ids=ids)
        self.client.persist()

    def query(self, text: str, n: int = 4) -> List[Tuple[str, Dict[str, Any], float]]:
        """Return (doc, meta, score) with a lightweight recency-aware score."""
        q_emb = self.embedder.encode([text])[0]
        res = self.col.query(query_embeddings=[q_emb], n_results=n)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        out: List[Tuple[str, Dict[str, Any], float]] = []
        for i, (d, m) in enumerate(zip(docs, metas)):
            approx_sim = 1.0 - (i * 0.05)  # monotonic fallback (Chroma doesn't return embeddings here)
            ts = float(m.get("ts", now()))
            score = 0.75 * approx_sim + 0.25 * recency_boost(ts)
            out.append((d, m, score))
        return out

# ---------- Public API ----------
@dataclass
class MemoryManager:
    embedder: Embedder
    profile: ProfileStore
    episodic: ChromaStore
    docs: ChromaStore

    @classmethod
    def create(cls,
               embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
               episode_collection: str = "jarvis_episodes",
               docs_collection: str = "jarvis_files") -> "MemoryManager":
        emb = Embedder(embed_model_name)
        profile_db = MEM_DIR / "profile.sqlite3"
        return cls(
            embedder=emb,
            profile=ProfileStore(profile_db, emb),
            episodic=ChromaStore(episode_collection, emb),
            docs=ChromaStore(docs_collection, emb),
        )

    # --- PROFILE (facts) ---
    def save_fact(self, key: str, value: str):
        self.profile.upsert_fact(key, value)

    def recall_facts(self, query: str, top_k: int = 3) -> List[str]:
        hits = self.profile.search(query, top_k)
        return [f"{k}: {v}" for k, v, _ in hits]

    # --- EPISODES (summarized events) ---
    def should_store_episode(self, user_text: str, assistant_text: str) -> bool:
        txt = f"{user_text}\n{assistant_text}".lower()
        if "remember that" in user_text.lower():
            return True
        triggers = ("my name is", "i like", "i prefer", "birthday", "remind me", "meeting", "schedule", "task is", "todo", "decision is")
        return any(t in txt for t in triggers)

    def save_episode(self, summary: str, tags: Optional[List[str]] = None):
        tags = tags or []
        self.episodic.add([summary], [{"type": "episode", "tags": tags, "ts": now()}])

    def recall_episodes(self, query: str, top_k: int = 3) -> List[str]:
        hits = self.episodic.query(query, n=top_k)
        return [doc for doc, meta, _ in hits]

    # --- DOCS (RAG) ---
    def ingest_text(self, text: str, source: str):
        chunks = chunk_text(text, 800, 100)
        metas = [{"type": "file", "source": source, "i": i, "ts": now()} for i in range(len(chunks))]
        self.docs.add(chunks, metas)

    def recall_docs(self, query: str, top_k: int = 3) -> List[Tuple[str, Dict[str, Any]]]:
        hits = self.docs.query(query, n=top_k)
        return [(doc, meta) for doc, meta, _ in hits]

    # --- HYBRID RECALL (fast) ---
    def hybrid_recall(self, query: str, want_docs: bool = False, k_facts: int = 3, k_eps: int = 3) -> List[str]:
        facts = self.recall_facts(query, k_facts)
        eps = self.recall_episodes(query, k_eps)
        out = []
        out.extend([f"- FACT: {f}" for f in facts])
        out.extend([f"- NOTE: {e}" for e in eps])
        if want_docs:
            docs = self.recall_docs(query, 3)
            out.extend([f"- DOC[{m.get('source','?')}]: {t[:180]}" for t, m in docs])
        return out

# ---------- Helpers ----------
def chunk_text(text: str, size: int = 800, overlap: int = 120) -> List[str]:
    out, i, n = [], 0, len(text)
    while i < n:
        out.append(text[i:i+size])
        i += max(1, size - overlap)
    return out
