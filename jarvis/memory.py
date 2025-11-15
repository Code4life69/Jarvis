# path: jarvis/memory.py
"""
3-tier memory with migration:
- Profile facts (SQLite + embeddings)
- Episodic summaries (Chroma PersistentClient)
- Docs/RAG (Chroma PersistentClient)
Fast hybrid recall with recency boost. Thread-safe caches.
"""

from __future__ import annotations
import sqlite3
import threading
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

# ---------------- Utils ----------------
def now() -> float:
    return time.time()

def cosine(a: List[float], b: List[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))

def recency_boost(ts: float, half_life_days: float = 14.0) -> float:
    age_days = max(0.0, (now() - ts) / 86400.0)
    return 2 ** (-age_days / half_life_days)

def norm_key(s: str) -> str:
    return " ".join(s.strip().lower().split())

def chunk_text(text: str, size: int = 800, overlap: int = 120) -> List[str]:
    out, i, n = [], 0, len(text)
    while i < n:
        out.append(text[i:i + size])
        i += max(1, size - overlap)
    return out

# ------------- Embedder (LRU, thread-safe) -------------
class LRUCache:
    def __init__(self, cap: int = 512):
        self.cap = cap
        self._d: Dict[str, Tuple[List[float], float]] = {}
        self._lock = threading.RLock()

    def get(self, k: str) -> Optional[List[float]]:
        with self._lock:
            v = self._d.get(k)
            if not v:
                return None
            emb, _ = v
            self._d[k] = (emb, now())
            return emb

    def put(self, k: str, emb: List[float]):
        with self._lock:
            self._d[k] = (emb, now())
            if len(self._d) > self.cap:
                oldest = min(self._d.items(), key=lambda kv: kv[1][1])[0]
                self._d.pop(oldest, None)

class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.cache = LRUCache(1024)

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

# ---------------- Profile (SQLite) ----------------
class ProfileStore:
    """
    Small, ultra-fast K/V for personal facts with fuzzy search (embedding).
    SQLite is opened with check_same_thread=False for GUI worker threads.
    """
    def __init__(self, db_path: Path, embedder: Embedder):
        self.embedder = embedder
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._lock = threading.RLock()
        self._init()

    def _init(self):
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS facts(
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL,
              updated REAL NOT NULL,
              embedding BLOB
            )""")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS reward_log(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              delta REAL NOT NULL,
              note TEXT,
              ts REAL NOT NULL
            )""")
            self.conn.commit()

    def upsert_fact(self, key: str, value: str):
        k = norm_key(key)
        emb = self.embedder.encode_cached(f"{k}: {value}")
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("SELECT value FROM facts WHERE key=?", (k,))
            row = cur.fetchone()
            if row:
                if norm_key(row[0]) != norm_key(value):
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

    def get(self, key: str) -> Optional[str]:
        k = norm_key(key)
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("SELECT value FROM facts WHERE key=?", (k,))
            row = cur.fetchone()
        return row[0] if row else None

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        q_emb = self.embedder.encode_cached(query)
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("SELECT key, value, updated, embedding FROM facts")
            scored: List[Tuple[str, str, float]] = []
            for key, value, updated, emb_blob in cur.fetchall():
                if not emb_blob:
                    continue
                emb = pickle.loads(emb_blob)
                sim = cosine(q_emb, emb)
                score = 0.9 * sim + 0.1 * recency_boost(updated)
                scored.append((key, value, score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:top_k]

    def insert_reward(self, delta: float, note: str):
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(
                "INSERT INTO reward_log(delta, note, ts) VALUES(?,?,?)",
                (delta, note, now()),
            )
            self.conn.commit()

    def reward_summary(self) -> Dict[str, float]:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("SELECT COALESCE(SUM(delta),0), COUNT(*), COALESCE(MAX(ts),0) FROM reward_log")
            total, count, last_ts = cur.fetchone()
        return {"total": float(total or 0.0), "count": int(count or 0), "last_ts": float(last_ts or 0.0)}

    def recent_rewards(self, limit: int = 5) -> List[Tuple[float, str, float]]:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT delta, COALESCE(note,''), ts FROM reward_log ORDER BY ts DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()
        return [(float(delta), note, float(ts)) for delta, note, ts in rows]

# -------------- Chroma (PersistentClient) --------------
class ChromaStore:
    """
    Episodes/Docs store using PersistentClient (correct persistence API).
    """
    def __init__(self, collection: str, embedder: Embedder):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(MEM_DIR), settings=ChromaSettings(anonymized_telemetry=False))
        try:
            self.col = self.client.get_collection(collection)
        except Exception:
            self.col = self.client.create_collection(collection)

    def add(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None):
        embs = self.embedder.encode(documents)
        if ids is None:
            ids = [f"{int(now()*1000)}-{i}" for i in range(len(documents))]
        self.col.add(documents=documents, embeddings=embs, metadatas=metadatas, ids=ids)

    def query(self, text: str, n: int = 4) -> List[Tuple[str, Dict[str, Any], float]]:
        q_emb = self.embedder.encode([text])[0]
        res = self.col.query(query_embeddings=[q_emb], n_results=n)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        out: List[Tuple[str, Dict[str, Any], float]] = []
        for i, (d, m) in enumerate(zip(docs, metas)):
            approx_sim = 1.0 - (i * 0.05)
            ts = float(m.get("ts", now()))
            score = 0.75 * approx_sim + 0.25 * recency_boost(ts)
            out.append((d, m, score))
        return out

# --------------- MemoryManager facade ---------------
@dataclass
class MemoryManager:
    embedder: Embedder
    profile: ProfileStore
    episodic: ChromaStore
    docs: ChromaStore

    @classmethod
    def create(cls,
               embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
               collection_base: Optional[str] = None,
               episode_collection: Optional[str] = None,
               docs_collection: Optional[str] = None) -> "MemoryManager":
        emb = Embedder(embed_model_name)
        profile_db = MEM_DIR / "profile.sqlite3"
        episodes_name = episode_collection or (
            f"{collection_base}_episodes" if collection_base else "jarvis_episodes"
        )
        docs_name = docs_collection or (
            f"{collection_base}_files" if collection_base else "jarvis_files"
        )
        return cls(
            embedder=emb,
            profile=ProfileStore(profile_db, emb),
            episodic=ChromaStore(episodes_name, emb),
            docs=ChromaStore(docs_name, emb),
        )

    # ---- Profile (facts) ----
    def save_fact(self, key: str, value: str):
        self.profile.upsert_fact(key, value)

    def get_fact(self, key: str) -> Optional[str]:
        return self.profile.get(key)

    def recall_facts(self, query: str, top_k: int = 3) -> List[str]:
        hits = self.profile.search(query, top_k)
        return [f"{k}: {v}" for k, v, _ in hits]

    # ---- Episodic (summaries) ----
    def should_store_episode(self, user_text: str, assistant_text: str) -> bool:
        txt = f"{user_text}\n{assistant_text}".lower()
        if "remember that" in user_text.lower():
            return True
        triggers = (
            "my name is", "i am called", "call me",
            "i like", "i prefer", "favorite", "favourite",
            "birthday", "remind me", "meeting", "schedule",
            "task is", "todo", "decision is", "we decided"
        )
        return any(t in txt for t in triggers)

    def save_episode(self, summary: str, tags: Optional[List[str]] = None):
        tags = tags or []
        tag_value = ",".join(tags) if tags else ""
        self.episodic.add([summary], [{"type": "episode", "tags": tag_value, "ts": now()}])

    def recall_episodes(self, query: str, top_k: int = 3) -> List[str]:
        hits = self.episodic.query(query, n=top_k)
        return [doc for doc, meta, _ in hits]

    # ---- Docs (RAG) ----
    def ingest_text(self, text: str, source: str):
        chunks = chunk_text(text, 800, 100)
        metas = [{"type": "file", "source": source, "i": i, "ts": now()} for i in range(len(chunks))]
        self.docs.add(chunks, metas)

    def recall_docs(self, query: str, top_k: int = 3) -> List[Tuple[str, Dict[str, Any]]]:
        hits = self.docs.query(query, n=top_k)
        return [(doc, meta) for doc, meta, _ in hits]

    # ---- Hybrid recall ----
    def hybrid_recall(self, query: str, want_docs: bool = False, k_facts: int = 3, k_eps: int = 3) -> List[str]:
        facts = self.recall_facts(query, k_facts)
        eps = self.recall_episodes(query, k_eps)
        out: List[str] = []
        out.extend([f"- FACT: {f}" for f in facts])
        out.extend([f"- NOTE: {e}" for e in eps])
        if want_docs:
            docs = self.recall_docs(query, 3)
            out.extend([f"- DOC[{m.get('source','?')}]: {t[:200]}" for t, m in docs])
        return out

    def recall_context(self, query: str, top_k: int = 6) -> List[str]:
        """Backwards-compatible helper for legacy code paths."""
        k_facts = min(3, top_k)
        k_eps = max(0, top_k - k_facts)
        lines = self.hybrid_recall(query, want_docs=False, k_facts=k_facts, k_eps=k_eps)
        return [line.lstrip("- ").strip() for line in lines][:top_k]

    # ---- Rewards ----
    def log_reward(self, delta: float, note: str = ""):
        self.profile.insert_reward(delta, note)

    def reward_snapshot(self) -> Dict[str, float]:
        return self.profile.reward_summary()

    def recent_rewards(self, limit: int = 5) -> List[Tuple[float, str, float]]:
        return self.profile.recent_rewards(limit)

# ---------------- Migration helpers ----------------
def migrate_legacy_collection_to_new_layout(
    legacy_collection_name: str,
    episode_collection: str = "jarvis_episodes",
    docs_collection: str = "jarvis_files",
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Dict[str, int]:
    """
    Best-effort migration from legacy single Chroma collection in MEM_DIR.
    - 'file' type -> Docs; everything else -> Episodic (truncated).
    """
    stats = {"legacy_found": 0, "moved_to_docs": 0, "moved_to_episodes": 0}
    marker = MEM_DIR / f".migrated_{legacy_collection_name}"
    if marker.exists():
        return stats
    emb = Embedder(embed_model_name)
    client = chromadb.PersistentClient(path=str(MEM_DIR), settings=ChromaSettings(anonymized_telemetry=False))
    try:
        legacy = client.get_collection(legacy_collection_name)
    except Exception:
        return stats  # nothing to do

    episodes = ChromaStore(episode_collection, emb)
    docs = ChromaStore(docs_collection, emb)

    offset, limit = 0, 500
    while True:
        batch = legacy.get(include=["documents", "metadatas", "ids"], limit=limit, offset=offset)
        docs_list = batch.get("documents") or []
        metas_list = batch.get("metadatas") or []
        if not docs_list:
            break
        stats["legacy_found"] += len(docs_list)

        ep_docs, ep_metas, doc_docs, doc_metas = [], [], [], []
        for doc, meta in zip(docs_list, metas_list):
            m = meta or {}
            if m.get("type") == "file":
                doc_docs.append(doc)
                doc_metas.append({"type": "file", "source": m.get("source", "legacy"), "i": m.get("i", 0), "ts": m.get("ts", now())})
                stats["moved_to_docs"] += 1
            else:
                ep_docs.append(doc[:400])
                ep_metas.append({"type": "episode", "tags": ["legacy"], "ts": m.get("ts", now())})
                stats["moved_to_episodes"] += 1
        if ep_docs:
            episodes.add(ep_docs, ep_metas)
        if doc_docs:
            docs.add(doc_docs, doc_metas)
        offset += limit

    try:
        marker.touch(exist_ok=True)
    except Exception:
        pass
    return stats
