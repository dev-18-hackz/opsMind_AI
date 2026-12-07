"""Saved answers, so that a question asked again is answered instantly.

A saved answer is reused only when everything that produced it is the same:

* the question, ignoring letter case, spacing and final punctuation;
* the passages found for it (section names and exact text), so re-indexing
  changed documents means old answers are no longer used;
* the instructions given to the model (the answer style's prompt);
* the model and its settings (name, temperature, seed, length limits).

The model runs with temperature 0 and a fixed seed, so asking it again would
normally give the same reply: the cache changes how fast an answer comes, not
what it says. Answers cut off at the length limit are not saved.

Saved in a single SQLite file. If the file cannot be read or written, the
cache behaves as empty and the question goes to the model as usual.
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from opsmind.generation.base import Generation, Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    key TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    model TEXT NOT NULL,
    generation TEXT NOT NULL,
    saved_at TEXT NOT NULL
)
"""


def normalise_question(question: str) -> str:
    """'  How many leave days?? ' and 'how many leave days' give the same text."""
    text = " ".join(question.lower().split())
    return re.sub(r"[\s?.!]+$", "", text)


def cache_key(namespace: str, messages: Sequence[Message]) -> str:
    """Fingerprint of the model settings and the exact messages it would be sent."""
    payload = json.dumps([namespace, [[m.role, m.content] for m in messages]], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AnswerCache:
    def __init__(self, path: Path, *, namespace: str) -> None:
        """``namespace`` describes the model and its settings; change it and nothing matches."""
        self.path = Path(path)
        self.namespace = namespace
        self.last_error: str | None = None

    def get(self, messages: Sequence[Message]) -> Generation | None:
        try:
            with closing(self._connect()) as db:
                row = db.execute(
                    "SELECT generation FROM answers WHERE key = ?",
                    (cache_key(self.namespace, messages),),
                ).fetchone()
        except (sqlite3.Error, OSError) as error:
            self.last_error = str(error)
            return None
        if row is None:
            return None
        try:
            return Generation(**json.loads(row[0]))
        except (TypeError, ValueError) as error:  # saved by an older, different version
            self.last_error = str(error)
            return None

    def put(self, question: str, messages: Sequence[Message], generation: Generation) -> bool:
        """Save an answer. Returns False if it was not saved (cut off, or the file failed)."""
        if generation.hit_token_limit:
            return False
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?)",
                    (
                        cache_key(self.namespace, messages),
                        question,
                        generation.model,
                        json.dumps(asdict(generation), ensure_ascii=False),
                        datetime.now(UTC).isoformat(timespec="seconds"),
                    ),
                )
        except (sqlite3.Error, OSError) as error:
            self.last_error = str(error)
            return False
        return True

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with closing(self._connect()) as db:
            return db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]

    def clear(self) -> int:
        """Delete every saved answer (for all models); return how many there were."""
        if not self.path.exists():
            return 0
        with closing(self._connect()) as db, db:
            removed = db.execute("DELETE FROM answers").rowcount
        return removed

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        db.execute(_SCHEMA)
        return db
