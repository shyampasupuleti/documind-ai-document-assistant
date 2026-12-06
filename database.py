
"""
SQLite Database Manager for AI Document Assistant.

Stores:
- Documents and metadata
- Extracted PDF pages
- OCR extraction diagnostics
- RAG chunks and embedding mappings
- Chat sessions
- Chat messages

Features:
- Persistent SQLite storage
- Foreign-key constraints
- Transaction management
- WAL mode
- Duplicate document prevention
- JSON metadata storage
- Safe database migrations
- Transactional page and chunk replacement
"""

import sqlite3
import json
import uuid

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional, List, Dict


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

DATABASE_PATH = DATA_DIR / "app.db"


# =====================================================
# DATABASE CONNECTION
# =====================================================

@contextmanager
def get_connection():
    """
    Create a SQLite connection with transaction handling.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    connection.execute(
        "PRAGMA busy_timeout = 30000"
    )

    try:
        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# =====================================================
# INITIALIZE DATABASE
# =====================================================

def initialize_database():
    """
    Create all database tables and indexes.

    Existing database contents are preserved.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with get_connection() as conn:

        conn.execute(
            "PRAGMA journal_mode = WAL"
        )

        conn.executescript("""

        CREATE TABLE IF NOT EXISTS documents (

            id TEXT PRIMARY KEY,

            filename TEXT NOT NULL,

            file_hash TEXT NOT NULL UNIQUE,

            file_path TEXT NOT NULL,

            file_size INTEGER,

            page_count INTEGER DEFAULT 0,

            status TEXT DEFAULT 'uploaded',

            error_message TEXT,

            created_at TEXT NOT NULL,

            updated_at TEXT NOT NULL

        );


        CREATE TABLE IF NOT EXISTS document_pages (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            document_id TEXT NOT NULL,

            page_number INTEGER NOT NULL,

            extracted_text TEXT,

            extraction_method TEXT,

            character_count INTEGER DEFAULT 0,

            ocr_error TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY(document_id)
                REFERENCES documents(id)
                ON DELETE CASCADE,

            UNIQUE(document_id, page_number)

        );


        CREATE TABLE IF NOT EXISTS document_chunks (

            id TEXT PRIMARY KEY,

            document_id TEXT NOT NULL,

            page_number INTEGER,

            chunk_index INTEGER NOT NULL,

            chunk_text TEXT NOT NULL,

            embedding_id INTEGER,

            metadata TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY(document_id)
                REFERENCES documents(id)
                ON DELETE CASCADE

        );


        CREATE INDEX IF NOT EXISTS
        idx_chunks_document
        ON document_chunks(document_id);


        CREATE INDEX IF NOT EXISTS
        idx_chunks_document_page
        ON document_chunks(
            document_id,
            page_number,
            chunk_index
        );


        CREATE INDEX IF NOT EXISTS
        idx_pages_document
        ON document_pages(document_id);


        CREATE TABLE IF NOT EXISTS chat_sessions (

            id TEXT PRIMARY KEY,

            title TEXT,

            created_at TEXT NOT NULL,

            updated_at TEXT NOT NULL

        );


        CREATE TABLE IF NOT EXISTS chat_messages (

            id TEXT PRIMARY KEY,

            session_id TEXT NOT NULL,

            role TEXT NOT NULL,

            content TEXT NOT NULL,

            provider TEXT,

            sources TEXT,

            created_at TEXT NOT NULL,

            FOREIGN KEY(session_id)
                REFERENCES chat_sessions(id)
                ON DELETE CASCADE

        );


        CREATE INDEX IF NOT EXISTS
        idx_messages_session
        ON chat_messages(session_id);

        """)

        # -------------------------------------------------
        # Safe migration: OCR diagnostics.
        # -------------------------------------------------

        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(document_pages)"
            ).fetchall()
        }

        if "ocr_error" not in columns:

            conn.execute("""
                ALTER TABLE document_pages
                ADD COLUMN ocr_error TEXT
            """)


# =====================================================
# HELPERS
# =====================================================

def current_timestamp() -> str:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def generate_id() -> str:
    """Generate a unique identifier."""

    return str(uuid.uuid4())


def decode_json(
    value: Optional[str],
    default=None
):
    """Safely decode JSON stored in SQLite."""

    if default is None:
        default = {}

    if not value:
        return default

    try:
        return json.loads(value)

    except (json.JSONDecodeError, TypeError):
        return default


# =====================================================
# DOCUMENT OPERATIONS
# =====================================================

def add_document(
    filename: str,
    file_hash: str,
    file_path: str,
    file_size: int
) -> str:
    """Register a new document."""

    if not filename or not file_hash or not file_path:
        raise ValueError(
            "Filename, file hash, and file path are required."
        )

    if not isinstance(file_size, int) or file_size < 0:
        raise ValueError(
            "File size must be a non-negative integer."
        )

    document_id = generate_id()

    now = current_timestamp()

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO documents (
                id,
                filename,
                file_hash,
                file_path,
                file_size,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                file_hash,
                file_path,
                file_size,
                now,
                now
            )
        )

    return document_id


def get_document(
    document_id: str
) -> Optional[Dict]:

    with get_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        return dict(row) if row else None


def get_document_by_hash(
    file_hash: str
) -> Optional[Dict]:

    with get_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE file_hash = ?
            """,
            (file_hash,)
        ).fetchone()

        return dict(row) if row else None


def get_all_documents() -> List[Dict]:

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM documents
            ORDER BY created_at DESC
            """
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]


def update_document_status(
    document_id: str,
    status: str,
    error_message: Optional[str] = None,
    page_count: Optional[int] = None
):
    """Update document processing status."""

    allowed_statuses = {
        "uploaded",
        "processing",
        "processed",
        "failed"
    }

    if status not in allowed_statuses:
        raise ValueError(
            "Invalid document status."
        )

    if page_count is not None and page_count < 0:
        raise ValueError(
            "Page count cannot be negative."
        )

    with get_connection() as conn:

        cursor = conn.execute(
            """
            UPDATE documents

            SET
                status = ?,
                error_message = ?,
                page_count = COALESCE(?, page_count),
                updated_at = ?

            WHERE id = ?
            """,
            (
                status,
                error_message,
                page_count,
                current_timestamp(),
                document_id
            )
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Document not found: {document_id}"
            )


def delete_document(
    document_id: str
):
    """Delete a document and its dependent database records."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM documents
            WHERE id = ?
            """,
            (document_id,)
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Document not found: {document_id}"
            )


# =====================================================
# PAGE OPERATIONS
# =====================================================

def save_document_pages(
    document_id: str,
    pages: List[Dict]
):
    """
    Replace all stored pages for a document.

    The replacement occurs in one transaction.
    """

    if not isinstance(pages, list):
        raise TypeError(
            "Pages must be provided as a list."
        )

    now = current_timestamp()

    records = []

    seen_page_numbers = set()

    for page in pages:

        page_number = page.get("page")

        if (
            not isinstance(page_number, int)
            or isinstance(page_number, bool)
            or page_number < 1
        ):
            raise ValueError(
                "Every page must have a positive integer page number."
            )

        if page_number in seen_page_numbers:
            raise ValueError(
                f"Duplicate page number: {page_number}"
            )

        seen_page_numbers.add(page_number)

        text = page.get("text", "")

        if not isinstance(text, str):
            raise TypeError(
                "Extracted page text must be a string."
            )

        records.append((
            document_id,
            page_number,
            text,
            page.get("extraction_method"),
            page.get("character_count", len(text)),
            page.get("ocr_error"),
            now
        ))

    with get_connection() as conn:

        # Verify document exists.
        document = conn.execute(
            """
            SELECT id
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        if not document:
            raise ValueError(
                "Cannot save pages: document does not exist."
            )

        # Remove stale pages from previous processing.
        conn.execute(
            """
            DELETE FROM document_pages
            WHERE document_id = ?
            """,
            (document_id,)
        )

        if records:

            conn.executemany(
                """
                INSERT INTO document_pages (
                    document_id,
                    page_number,
                    extracted_text,
                    extraction_method,
                    character_count,
                    ocr_error,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                records
            )


def get_document_pages(
    document_id: str
) -> List[Dict]:

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM document_pages
            WHERE document_id = ?
            ORDER BY page_number
            """,
            (document_id,)
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]


# =====================================================
# CHUNK OPERATIONS
# =====================================================

def save_document_chunks(
    document_id: str,
    chunks: List[Dict]
):
    """
    Replace all stored chunks for a document.

    FAISS embedding positions are preserved in embedding_id.
    """

    if not isinstance(chunks, list):
        raise TypeError(
            "Chunks must be provided as a list."
        )

    now = current_timestamp()

    records = []

    seen_embedding_ids = set()

    for index, chunk in enumerate(chunks):

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Every chunk must contain non-empty text."
            )

        embedding_id = chunk.get("embedding_id")

        if (
            not isinstance(embedding_id, int)
            or isinstance(embedding_id, bool)
            or embedding_id < 0
        ):
            raise ValueError(
                "Every chunk must have a non-negative integer embedding_id."
            )

        if embedding_id in seen_embedding_ids:
            raise ValueError(
                f"Duplicate embedding ID: {embedding_id}"
            )

        seen_embedding_ids.add(embedding_id)

        metadata = chunk.get("metadata", {})

        if not isinstance(metadata, dict):
            raise TypeError(
                "Chunk metadata must be a dictionary."
            )

        metadata_json = json.dumps(metadata)

        records.append((
            chunk.get("id") or generate_id(),
            document_id,
            chunk.get("page"),
            chunk.get("chunk_index", index),
            text,
            embedding_id,
            metadata_json,
            now
        ))

    # Ensure FAISS positions are contiguous and zero-based.
    expected_ids = list(range(len(chunks)))

    if sorted(seen_embedding_ids) != expected_ids:
        raise ValueError(
            "Embedding IDs must be sequential, starting at zero."
        )

    with get_connection() as conn:

        document = conn.execute(
            """
            SELECT id
            FROM documents
            WHERE id = ?
            """,
            (document_id,)
        ).fetchone()

        if not document:
            raise ValueError(
                "Cannot save chunks: document does not exist."
            )

        # Replace old chunk records in the same transaction.
        conn.execute(
            """
            DELETE FROM document_chunks
            WHERE document_id = ?
            """,
            (document_id,)
        )

        if records:

            conn.executemany(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    page_number,
                    chunk_index,
                    chunk_text,
                    embedding_id,
                    metadata,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records
            )


def get_document_chunks(
    document_id: Optional[str] = None
) -> List[Dict]:
    """Retrieve stored chunks and decode their metadata."""

    with get_connection() as conn:

        if document_id:

            rows = conn.execute(
                """
                SELECT *
                FROM document_chunks
                WHERE document_id = ?
                ORDER BY embedding_id
                """,
                (document_id,)
            ).fetchall()

        else:

            rows = conn.execute(
                """
                SELECT *
                FROM document_chunks
                ORDER BY document_id, embedding_id
                """
            ).fetchall()

        results = []

        for row in rows:

            item = dict(row)

            item["metadata"] = decode_json(
                item.get("metadata"),
                {}
            )

            results.append(item)

        return results


# =====================================================
# CHAT SESSION OPERATIONS
# =====================================================

def create_chat_session(
    title: str = "New conversation"
) -> str:

    session_id = generate_id()

    now = current_timestamp()

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO chat_sessions (
                id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                title,
                now,
                now
            )
        )

    return session_id


def get_chat_sessions() -> List[Dict]:

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM chat_sessions
            ORDER BY updated_at DESC
            """
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]


def update_chat_session_title(
    session_id: str,
    title: str
):
    """Update a conversation title."""

    if not title or not title.strip():
        raise ValueError(
            "Conversation title cannot be empty."
        )

    with get_connection() as conn:

        cursor = conn.execute(
            """
            UPDATE chat_sessions

            SET
                title = ?,
                updated_at = ?

            WHERE id = ?
            """,
            (
                title.strip()[:100],
                current_timestamp(),
                session_id
            )
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Chat session not found: {session_id}"
            )


def delete_chat_session(
    session_id: str
):
    """Delete a conversation and its messages."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM chat_sessions
            WHERE id = ?
            """,
            (session_id,)
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Chat session not found: {session_id}"
            )


# =====================================================
# CHAT MESSAGE OPERATIONS
# =====================================================

def save_chat_message(
    session_id: str,
    role: str,
    content: str,
    provider: Optional[str] = None,
    sources: Optional[List[Dict]] = None
) -> str:
    """Save a user or assistant message."""

    if role not in {"user", "assistant"}:
        raise ValueError(
            "Role must be user or assistant."
        )

    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "Message content cannot be empty."
        )

    message_id = generate_id()

    now = current_timestamp()

    sources_json = json.dumps(sources or [])

    with get_connection() as conn:

        session = conn.execute(
            """
            SELECT id
            FROM chat_sessions
            WHERE id = ?
            """,
            (session_id,)
        ).fetchone()

        if not session:
            raise ValueError(
                "Chat session does not exist."
            )

        conn.execute(
            """
            INSERT INTO chat_messages (
                id,
                session_id,
                role,
                content,
                provider,
                sources,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                session_id,
                role,
                content,
                provider,
                sources_json,
                now
            )
        )

        conn.execute(
            """
            UPDATE chat_sessions
            SET updated_at = ?
            WHERE id = ?
            """,
            (
                now,
                session_id
            )
        )

    return message_id


def get_chat_messages(
    session_id: str
) -> List[Dict]:

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (session_id,)
        ).fetchall()

        results = []

        for row in rows:

            item = dict(row)

            item["sources"] = decode_json(
                item.get("sources"),
                []
            )

            results.append(item)

        return results


# =====================================================
# DATABASE INITIALIZATION
# =====================================================

def initialize():
    """Public initialization entry point."""

    initialize_database()
