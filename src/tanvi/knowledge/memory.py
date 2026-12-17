import os
import re
import sqlite3
import time as _time
from pathlib import Path
import sqlite_vec
from fastembed import TextEmbedding
from tanvi.utils.logger import get_logger

logger = get_logger("Memory")
from tanvi.paths import PROJECT_ROOT  # noqa: E402  (single anchor)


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
                    content TEXT,
                    status TEXT DEFAULT 'active',
                    superseded_by INTEGER,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    replaced_at DATETIME
                )
                """
            )
            existing_cols = {
                row[1] for row in self.db.execute("PRAGMA table_info(facts)").fetchall()
            }
            if "status" not in existing_cols:
                self.db.execute("ALTER TABLE facts ADD COLUMN status TEXT DEFAULT 'active'")
            if "superseded_by" not in existing_cols:
                self.db.execute("ALTER TABLE facts ADD COLUMN superseded_by INTEGER")
            if "replaced_at" not in existing_cols:
                self.db.execute("ALTER TABLE facts ADD COLUMN replaced_at DATETIME")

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
    def _extract_single_valued_slot(text: str):
        """
        Extracts a normalized (subject_attribute, value) pair for single-valued assertions
        such as 'Favourite colour is blue' or 'My laptop is an HP ProBook'.
        Multi-valued preferences ('I like dosa for breakfast') return None so distinct likes coexist.
        """
        clean = re.sub(r"[.!?]+$", "", (text or "").strip().lower())
        clean = re.sub(r"\s+", " ", clean)
        if not clean:
            return None

        # Strip optional leading speaker framing
        clean_stripped = re.sub(r"^(?:the )?user(?:'s)?\s+", "", clean)
        clean_stripped = re.sub(r"^my\s+", "", clean_stripped)

        m_copula = re.match(r"^(.+?)\s+\b(?:is|are|am)\b\s+(.+)$", clean_stripped)
        if m_copula:
            attr = m_copula.group(1).strip()
            val = m_copula.group(2).strip()
            if attr and val:
                return attr, val

        m_single_loc = re.match(r"^(?:i\s+)?\b(live\s+in|lives\s+in|work\s+at|works\s+at)\b\s+(.+)$", clean_stripped)
        if m_single_loc:
            rel = m_single_loc.group(1).replace("lives in", "live in").replace("works at", "work at")
            val = m_single_loc.group(2).strip()
            return rel, val

        return None

    @classmethod
    def _facts_contradict_or_update(cls, old_text: str, new_text: str, cosine_dist: float) -> bool:
        """
        Returns True ONLY when the new fact asserts a different value for the SAME
        single-valued subject + attribute (never deletes distinct preferences or attributes).
        """
        norm_old = re.sub(r"\s+", " ", (old_text or "").strip().lower())
        norm_new = re.sub(r"\s+", " ", (new_text or "").strip().lower())
        if norm_old == norm_new:
            return True

        old_slot = cls._extract_single_valued_slot(old_text)
        new_slot = cls._extract_single_valued_slot(new_text)
        if old_slot and new_slot:
            old_attr, old_val = old_slot
            new_attr, new_val = new_slot
            return old_attr == new_attr and old_val != new_val

        return False

    def _archive_fact_ids(self, ids, status: str = "replaced", superseded_by: int = None):
        """Non-destructively archives facts (never hard-deletes rows from facts)."""
        if not ids:
            return 0
        with self.db:
            for fid in ids:
                self.db.execute(
                    "UPDATE facts SET status = ?, superseded_by = ?, replaced_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (status, superseded_by, fid),
                )
                self.db.execute("DELETE FROM vec_facts WHERE rowid = ?", (fid,))
        return len(ids)

    def save_memory(self, text: str) -> dict:
        """Embeds and saves a memory fact, softly archiving any contradicting older fact."""
        text = (text or "").strip()
        if not text:
            return {"saved": False, "replaced": []}

        row = self.db.execute(
            "SELECT id, COALESCE(status, 'active') FROM facts WHERE content = ?",
            (text,),
        ).fetchone()
        embedding = list(self.model.embed([text]))[0]
        serialized = sqlite_vec.serialize_float32(embedding)

        if row:
            existing_id, existing_status = row
            if existing_status == "active":
                return {"saved": False, "replaced": []}
            # Reactivate previously archived exact fact
            with self.db:
                self.db.execute(
                    "UPDATE facts SET status = 'active', superseded_by = NULL, replaced_at = NULL WHERE id = ?",
                    (existing_id,),
                )
                self.db.execute("DELETE FROM vec_facts WHERE rowid = ?", (existing_id,))
                self.db.execute(
                    "INSERT INTO vec_facts(rowid, embedding) VALUES (?, ?)",
                    (existing_id, serialized),
                )
            return {"saved": True, "replaced": [], "reactivated": True}

        count = self.db.execute("SELECT COUNT(*) FROM facts WHERE COALESCE(status, 'active') = 'active'").fetchone()[0]
        superseded = []
        if count > 0:
            nearest = self.db.execute(
                """
                SELECT facts.id, facts.content, vec_distance_cosine(vec_facts.embedding, ?) AS distance
                FROM vec_facts
                JOIN facts ON facts.id = vec_facts.rowid
                WHERE COALESCE(facts.status, 'active') = 'active'
                ORDER BY distance ASC
                LIMIT 5
                """,
                (serialized,),
            ).fetchall()
            for fid, old_content, dist in nearest:
                safe_dist = float(dist) if dist is not None else 1.0
                if self._facts_contradict_or_update(old_content, text, safe_dist):
                    superseded.append((fid, old_content))

        with self.db:
            cursor = self.db.execute("INSERT INTO facts (content, status) VALUES (?, 'active')", (text,))
            new_rowid = cursor.lastrowid
            self.db.execute(
                "INSERT INTO vec_facts(rowid, embedding) VALUES (?, ?)",
                (new_rowid, serialized),
            )

        replaced_texts = []
        if superseded:
            self._archive_fact_ids([fid for fid, _ in superseded], status="replaced", superseded_by=new_rowid)
            replaced_texts = [old_c for _, old_c in superseded]
            for old_c in replaced_texts:
                logger.info(f"🔄 Archived contradicting memory '{old_c}' -> '{text}'")
        else:
            logger.info(f"💾 Saving to vector memory: '{text}'")

        return {"saved": True, "replaced": replaced_texts}

    def forget_memory(self, query: str, max_distance: float = 0.35) -> int:
        """Soft-archives active facts matching substring or close semantic similarity to `query`."""
        query = (query or "").strip()
        if not query:
            return 0

        rows = self.db.execute(
            "SELECT id, content FROM facts WHERE COALESCE(status, 'active') = 'active'"
        ).fetchall()
        q_lower = query.lower()
        to_archive = [fid for fid, content in rows if q_lower in content.lower()]

        if not to_archive and rows:
            q_emb = sqlite_vec.serialize_float32(list(self.model.embed([query]))[0])
            nearest = self.db.execute(
                """
                SELECT facts.id, facts.content, vec_distance_cosine(vec_facts.embedding, ?) AS distance
                FROM vec_facts
                JOIN facts ON facts.id = vec_facts.rowid
                WHERE COALESCE(facts.status, 'active') = 'active'
                ORDER BY distance ASC
                LIMIT 3
                """,
                (q_emb,),
            ).fetchall()
            to_archive = [
                fid for fid, _, dist in nearest
                if dist is not None and float(dist) <= max_distance
            ]

        removed = self._archive_fact_ids(to_archive, status="forgotten")
        if removed:
            logger.info(f"🧹 Archived {removed} memory item(s) matching '{query}'.")
        return removed

    def search_memory(self, query: str, k=5) -> str:
        """Retrieves the top-k most relevant active memories for the query using cosine distance."""
        count = self.db.execute("SELECT COUNT(*) FROM facts WHERE COALESCE(status, 'active') = 'active'").fetchone()[0]
        if count == 0:
            return ""

        query_embedding = list(self.model.embed([query]))[0]
        results = self.db.execute(
            """
            SELECT facts.content, facts.created_at, vec_distance_cosine(vec_facts.embedding, ?) AS distance
            FROM vec_facts
            JOIN facts ON facts.id = vec_facts.rowid
            WHERE COALESCE(facts.status, 'active') = 'active'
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
