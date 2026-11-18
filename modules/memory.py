import os
import logging
import sqlite3
import time as _time
import sqlite_vec
from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

class MemoryManager:
    def __init__(self, db_path="data/memory.db", legacy_file="data/memory.txt"):
        self.db_path = db_path
        self.legacy_file = legacy_file
        
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        
        # Load the embedding model (this downloads weights on the first run)
        logger.info("Loading AI memory engine (FastEmbed)...")
        _t0 = _time.perf_counter()
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
        logger.info(f"Memory engine ready in {_time.perf_counter() - _t0:.1f}s")
        
        # Initialize SQLite + Vector Extension
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        
        self._init_db()
        self._migrate_legacy_memory()

    def _init_db(self):
        with self.db:
            self.db.execute('''
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT UNIQUE,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            # sqlite-vec uses vec0 for virtual tables
            self.db.execute('''
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts USING vec0(
                    embedding float[384]
                )
            ''')

    def _migrate_legacy_memory(self):
        """Migrates data from the old memory.txt file if it exists."""
        if not os.path.exists(self.legacy_file):
            return
            
        logger.info("Migrating legacy memory.txt to SQLite Vector DB...")
        with open(self.legacy_file, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("Important things"):
                    continue
                if stripped.startswith("- "):
                    fact = stripped[2:]
                    self.save_memory(fact)
                else:
                    self.save_memory(stripped)
                    
        # Rename legacy file to prevent re-migration
        os.rename(self.legacy_file, self.legacy_file + ".bak")
        logger.info("Migration complete.")

    def save_memory(self, text: str):
        """Embeds and saves a new memory fact."""
        text = text.strip()
        if not text:
            return
            
        logger.info(f"💾 Saving to vector memory: '{text}'")
        
        # Check if exactly this fact already exists
        cursor = self.db.execute("SELECT id FROM facts WHERE content = ?", (text,))
        if cursor.fetchone():
            return
            
        # Generate embedding
        embedding = list(self.model.embed([text]))[0]
        
        with self.db:
            cursor = self.db.execute("INSERT INTO facts (content) VALUES (?)", (text,))
            rowid = cursor.lastrowid
            
            # Insert into vector table mapping to the same rowid
            self.db.execute(
                "INSERT INTO vec_facts(rowid, embedding) VALUES (?, ?)", 
                (rowid, sqlite_vec.serialize_float32(embedding))
            )

    def search_memory(self, query: str, k=5) -> str:
        """Retrieves the top-k most relevant memories for the given query using cosine distance."""
        # Check if database is empty to avoid unnecessary embedding
        count = self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        if count == 0:
            return ""
            
        query_embedding = list(self.model.embed([query]))[0]
        
        # SQLite-vec semantic search
        results = self.db.execute('''
            SELECT facts.content, facts.created_at, vec_distance_cosine(vec_facts.embedding, ?) AS distance
            FROM vec_facts
            JOIN facts ON facts.id = vec_facts.rowid
            ORDER BY distance ASC
            LIMIT ?
        ''', (sqlite_vec.serialize_float32(query_embedding), k)).fetchall()
        
        if not results:
            return ""
            
        # Format the retrieved facts into a bulleted string with timestamps
        memories = [f"- [{r[1]}] {r[0]}" for r in results]
        return "\n".join(memories)
