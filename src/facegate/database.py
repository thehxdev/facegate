import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass
class IdentityRecord:
    id: str
    name: str
    embedding: np.ndarray
    created_at: str
    meta: dict[str, Any] = field(default_factory=dict)


class FaceDatabase:
    """SQLite-backed persistent store for facial embeddings and identity metadata."""

    def __init__(self, db_path: str | Path = "facegate.db") -> None:
        self.db_path = str(db_path)
        # Ensure parent directory exists
        db_dir = Path(self.db_path).parent
        if db_dir and not db_dir.exists():
            db_dir.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        """Create necessary schema and indexes."""
        with self._conn:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identities (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    meta TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_identities_name ON identities(name);"
            )

    def save_identity(
        self,
        name: str,
        embedding: np.ndarray,
        meta: Optional[dict[str, Any]] = None,
    ) -> IdentityRecord:
        """Persist a new identity with its 128-d facial embedding."""
        if not name or not name.strip():
            raise ValueError("Identity name cannot be empty.")

        # Ensure embedding is 1D float32 contiguous array
        emb_arr = np.ascontiguousarray(embedding.reshape(-1), dtype=np.float32)
        emb_bytes = emb_arr.tobytes()

        record_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        meta_dict = meta if meta is not None else {}
        meta_json = json.dumps(meta_dict)

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO identities (id, name, embedding, created_at, meta)
                VALUES (?, ?, ?, ?, ?)
                """,
                (record_id, name.strip(), emb_bytes, created_at, meta_json),
            )
        self._checkpoint()

        return IdentityRecord(
            id=record_id,
            name=name.strip(),
            embedding=emb_arr,
            created_at=created_at,
            meta=meta_dict,
        )

    def get_identity(self, identity_id: str) -> Optional[IdentityRecord]:
        """Retrieve an identity record by unique ID."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT id, name, embedding, created_at, meta FROM identities WHERE id = ?",
            (identity_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        meta = json.loads(row["meta"])

        return IdentityRecord(
            id=row["id"],
            name=row["name"],
            embedding=emb,
            created_at=row["created_at"],
            meta=meta,
        )

    def list_identities(self) -> list[IdentityRecord]:
        """Retrieve all stored identity records."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT id, name, embedding, created_at, meta FROM identities ORDER BY created_at ASC")
        rows = cursor.fetchall()

        records = []
        for row in rows:
            emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            meta = json.loads(row["meta"])
            records.append(
                IdentityRecord(
                    id=row["id"],
                    name=row["name"],
                    embedding=emb,
                    created_at=row["created_at"],
                    meta=meta,
                )
            )
        return records

    def delete_identity(self, identity_id: str) -> bool:
        """Delete an identity record by ID. Returns True if a record was deleted."""
        with self._conn:
            cursor = self._conn.execute("DELETE FROM identities WHERE id = ?", (identity_id,))
            deleted = cursor.rowcount > 0
        self._checkpoint()
        return deleted

    def rename_identity(self, identity_id: str, name: str) -> bool:
        """Rename an identity. Rejects empty or duplicate names."""
        clean = name.strip()
        if not clean:
            raise ValueError("Identity name cannot be empty.")
        cursor = self._conn.execute(
            "SELECT id FROM identities WHERE lower(name) = lower(?) AND id <> ?",
            (clean, identity_id),
        )
        if cursor.fetchone() is not None:
            raise ValueError("Another identity already uses that name.")
        with self._conn:
            result = self._conn.execute(
                "UPDATE identities SET name = ? WHERE id = ?", (clean, identity_id)
            )
            changed = result.rowcount > 0
        self._checkpoint()
        return changed

    def _checkpoint(self) -> None:
        """Fold the WAL into the main database so committed rows survive restarts."""
        try:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass

    def count(self) -> int:
        """Return total number of registered identities."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM identities")
        return cursor.fetchone()[0]

    def close(self) -> None:
        """Close SQLite database connection."""
        self._conn.close()

    def __enter__(self) -> "FaceDatabase":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
