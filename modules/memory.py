import os
import re
import sqlite3
import time as _time
from pathlib import Path
import sqlite_vec
from fastembed import TextEmbedding
from utils.logger import get_logger

logger = get_logger("Memory")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MemoryManager:
    def __init__(self, db_path="data/memory.db", legacy_file="data/memory.txt", embedder=None):
        self.db_path = db_path if os.path.isabs(db_path) else str(PROJECT_ROOT / db_path)
        self.legacy_file = legacy_file if os.path.isabs(legacy_file) else str(PROJECT_ROOT / legacy_file)

        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        if embedder is not None:
            self.model = embedder
        else:
            logger.info("Loading AI memory engine (FastEmbed)...")
            _t0 = _time.perf_counter()
            self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
            logger.info(f"Memory engine ready in {_time.perf_counter() - _t0:.1f}s")

        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)

        self._init_db()
        self._migrate_legacy_memory()

    def _init_db(self):
        with self.db:
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT UNIQUE,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self.db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts USING vec0(
                    embedding float[384]
                )
                """
            )

    def _migrate_legacy_memory(self):
        """Migrates data from legacy memory.txt if present."""
        if not os.path.exists(self.legacy_file):
            return

        logger.info("Migrating legacy memory.txt to SQLite Vector DB...")
        with open(self.legacy_file, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("Important things"):
                    continue
                self.save_memory(stripped[2:] if stripped.startswith("- ") else stripped)

        os.rename(self.legacy_file, self.legacy_file + ".bak")
        logger.info("Migration complete.")

    @staticmethod
    def _facts_contradict_or_update(old_text: str, new_text: str, cosine_dist: float) -> bool:
        """
        Detects when a new memory supersedes an older contradicting fact (e.g.
        'Favourite colour is blue' -> 'Favourite colour is black').
        """
        if cosine_dist <= 0.01:
            return True

        old_words = re.findall(r"[a-z0-9]+", old_text.lower())
        new_words = re.findall(r"[a-z0-9]+", new_text.lower())
        if not old_words or not new_words:
            return False

        # Shared prefix of at least 2 meaningful words with a changed tail value
        shared_prefix = 0
        for w1, w2 in zip(old_words, new_words):
            if w1 == w2:
                shared_prefix += 1
            else:
                break
        if shared_prefix >= 2 and cosine_dist <= 0.35:
            return True

        overlap = len(set(old_words) & set(new_words)) / max(1, min(len(set(old_words)), len(set(new_words))))
        return cosine_dist <= 0.22 and overlap >= 0.55

    def _delete_fact_ids(self, ids):
        if not ids:
            return 0
        with self.db:
            for fid in ids:
                self.db.execute("DELETE FROM vec_facts WHERE rowid = ?", (fid,))
                self.db.execute("DELETE FROM facts WHERE id = ?", (fid,))
        return len(ids)

    def save_memory(self, text: str):
        """Embeds and saves a memory fact, automatically superseding contradicting older facts."""
        text = (text or "").strip()
        if not text:
            return

        cursor = self.db.execute("SELECT id FROM facts WHERE content = ?", (text,))
        if cursor.fetchone():
            return

        embedding = list(self.model.embed([text]))[0]
        serialized = sqlite_vec.serialize_float32(embedding)

        count = self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        superseded_ids = []
        if count > 0:
            nearest = self.db.execute(
                """
                SELECT facts.id, facts.content, vec_distance_cosine(vec_facts.embedding, ?) AS distance
                FROM vec_facts
                JOIN facts ON facts.id = vec_facts.rowid
                ORDER BY distance ASC
                LIMIT 3
                """,
                (serialized,),
            ).fetchall()
            for fid, old_content, dist in nearest:
                if self._facts_contradict_or_update(old_content, text, float(dist)):
                    superseded_ids.append((fid, old_content))

        if superseded_ids:
            self._delete_fact_ids([fid for fid, _ in superseded_ids])
            for _, old_c in superseded_ids:
                logger.info(f"🔄 Replaced contradicting memory '{old_c}' with '{text}'")
        else:
            logger.info(f"💾 Saving to vector memory: '{text}'")

        with self.db:
            cursor = self.db.execute("INSERT INTO facts (content) VALUES (?)", (text,))
            rowid = cursor.lastrowid
            self.db.execute(
                "INSERT INTO vec_facts(rowid, embedding) VALUES (?, ?)",
                (rowid, serialized),
            )

    def forget_memory(self, query: str, max_distance: float = 0.35) -> int:
        """Removes stored facts matching substring or close semantic similarity to `query`."""
        query = (query or "").strip()
        if not query:
            return 0

        # Direct substring check first
        rows = self.db.execute("SELECT id, content FROM facts").fetchall()
        q_lower = query.lower()
        to_delete = [fid for fid, content in rows if q_lower in content.lower()]

        if not to_delete and rows:
            q_emb = sqlite_vec.serialize_float32(list(self.model.embed([query]))[0])
            nearest = self.db.execute(
                """
                SELECT facts.id, facts.content, vec_distance_cosine(vec_facts.embedding, ?) AS distance
                FROM vec_facts
                JOIN facts ON facts.id = vec_facts.rowid
                ORDER BY distance ASC
                LIMIT 3
                """,
                (q_emb,),
            ).fetchall()
            to_delete = [fid for fid, _, dist in nearest if float(dist) <= max_distance]

        removed = self._delete_fact_ids(to_delete)
        if removed:
            logger.info(f"🧹 Forgot {removed} memory item(s) matching '{query}'.")
        return removed

    def search_memory(self, query: str, k=5) -> str:
        """Retrieves the top-k most relevant memories for the query using cosine distance."""
        count = self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        if count == 0:
            return ""

        query_embedding = list(self.model.embed([query]))[0]
        results = self.db.execute(
            """
            SELECT facts.content, facts.created_at, vec_distance_cosine(vec_facts.embedding, ?) AS distance
            FROM vec_facts
            JOIN facts ON facts.id = vec_facts.rowid
            ORDER BY distance ASC
            LIMIT ?
            """,
            (sqlite_vec.serialize_float32(query_embedding), k),
        ).fetchall()

        if not results:
            return ""
        return "\n".join(f"- [{r[1]}] {r[0]}" for r in results)

    def close(self):
        """Closes the SQLite database connection cleanly."""
        if getattr(self, "db", None) is not None:
            try:
                self.db.close()
            except Exception:
                pass
            self.db = None
