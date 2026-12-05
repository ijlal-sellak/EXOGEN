"""SQLite checkpoint storage. Session data never includes provider credentials."""

from contextlib import contextmanager
import os
from pathlib import Path
import re
import sqlite3
from typing import Iterator

from .schemas import ResearchState


class ResearchMemory:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def create(self, state: ResearchState) -> None:
        with self.connect() as connection:
            connection.execute("INSERT INTO sessions VALUES (?, ?)",
                               (state.research_id, state.model_dump_json()))

    def save(self, state: ResearchState) -> None:
        with self.connect() as connection:
            result = connection.execute("UPDATE sessions SET state = ? WHERE id = ?",
                                        (state.model_dump_json(), state.research_id))
            if result.rowcount != 1:
                raise ValueError("Unknown research session.")

    def load(self, research_id: str) -> ResearchState:
        with self.connect() as connection:
            row = connection.execute("SELECT state FROM sessions WHERE id = ?", (research_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown research session.")
        return ResearchState.model_validate_json(row[0])

    @contextmanager
    def lease(self, research_id: str) -> Iterator[None]:
        """Prevent two processes from resuming the same session simultaneously."""
        if not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", research_id):
            raise ValueError("Invalid research session identifier.")
        path = self.path.with_name(f"{self.path.stem}-{research_id}.lock")
        with path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                def lock() -> None:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                def lock() -> None:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                lock()
            except OSError as exc:
                raise ValueError("This research session is already running.") from exc
            yield  # Closing the descriptor releases the lock even after an exception.

