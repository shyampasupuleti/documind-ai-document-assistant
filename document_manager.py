
"""
Document Manager

Coordinates:
- PDF uploads and validation
- Duplicate detection and retry
- OCR and text extraction
- RAG chunking
- Embedding generation
- FAISS index persistence
- SQLite storage
- Document deletion and recovery
"""

import hashlib
import os
import uuid

from pathlib import Path
from typing import List, Dict, Any, Optional

import faiss

import database

from ocr_processor import extract_pdf

from rag_pipeline import (
    split_text_into_chunks,
    create_embeddings,
    create_vector_store
)


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

DOCUMENTS_DIR = DATA_DIR / "documents"

INDEXES_DIR = DATA_DIR / "indexes"

MAX_FILE_SIZE_MB = 100

ALLOWED_EXTENSION = ".pdf"


# =====================================================
# DIRECTORY INITIALIZATION
# =====================================================

def initialize_directories():
    """Create application storage directories."""

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    INDEXES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# =====================================================
# FILE HASH
# =====================================================

def calculate_file_hash(file_bytes: bytes) -> str:
    """Generate a SHA-256 hash for duplicate detection."""

    return hashlib.sha256(file_bytes).hexdigest()


# =====================================================
# FILE VALIDATION
# =====================================================

def validate_pdf(
    filename: str,
    file_bytes: bytes
):
    """Validate uploaded PDF filename, size, and signature."""

    if not filename or not filename.strip():
        raise ValueError("Filename is missing.")

    if Path(filename).suffix.lower() != ALLOWED_EXTENSION:
        raise ValueError("Only PDF files are supported.")

    if not isinstance(file_bytes, bytes):
        raise TypeError("PDF content must be provided as bytes.")

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    max_size = MAX_FILE_SIZE_MB * 1024 * 1024

    if len(file_bytes) > max_size:
        raise ValueError(
            f"PDF exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")


# =====================================================
# SAVE UPLOADED PDF
# =====================================================

def save_uploaded_pdf(
    filename: str,
    file_bytes: bytes
) -> Path:
    """Save an uploaded PDF using a unique filename."""

    initialize_directories()

    safe_filename = Path(filename).name

    unique_name = (
        f"{uuid.uuid4().hex}_{safe_filename}"
    )

    destination = DOCUMENTS_DIR / unique_name

    destination.write_bytes(file_bytes)

    return destination


# =====================================================
# FAISS INDEX PERSISTENCE
# =====================================================

def get_index_path(document_id: str) -> Path:
    """Return the FAISS index path for a document."""

    return INDEXES_DIR / f"{document_id}.faiss"


def save_faiss_index(
    document_id: str,
    index
) -> Path:
    """
    Save a FAISS index using a temporary file.

    The final index is replaced only after writing succeeds.
    """

    initialize_directories()

    destination = get_index_path(document_id)

    temporary_path = destination.with_suffix(".faiss.tmp")

    try:
        faiss.write_index(
            index,
            str(temporary_path)
        )

        os.replace(
            temporary_path,
            destination
        )

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()

        raise

    return destination


def load_faiss_index(document_id: str):
    """Load a document's FAISS index."""

    path = get_index_path(document_id)

    if not path.exists():
        raise FileNotFoundError(
            f"FAISS index not found for document {document_id}."
        )

    return faiss.read_index(str(path))


def delete_faiss_index(document_id: str):
    """Delete a document's FAISS index if it exists."""

    path = get_index_path(document_id)

    if path.exists():
        path.unlink()


# =====================================================
# DOCUMENT REGISTRATION
# =====================================================

def register_or_reuse_document(
    filename: str,
    file_hash: str,
    file_bytes: bytes
):
    """
    Register a new document or reuse an existing failed document.

    Returns:
        (document, is_duplicate)
    """

    existing = database.get_document_by_hash(file_hash)

    if existing:

        if existing["status"] == "processed":
            return existing, True

        if existing["status"] == "processing":
            raise RuntimeError(
                "This document is already being processed. "
                "Please wait before uploading it again."
            )

        # Failed document can be retried.
        return existing, False

    file_path = save_uploaded_pdf(
        filename,
        file_bytes
    )

    try:
        document_id = database.add_document(
            filename=filename,
            file_hash=file_hash,
            file_path=str(file_path),
            file_size=len(file_bytes)
        )

        document = database.get_document(document_id)

        if not document:
            raise RuntimeError(
                "Document was registered but could not be retrieved."
            )

        return document, False

    except Exception:
        # Another upload may have registered the same hash.
        file_path.unlink(missing_ok=True)

        existing = database.get_document_by_hash(file_hash)

        if existing:

            if existing["status"] == "processed":
                return existing, True

            if existing["status"] == "processing":
                raise RuntimeError(
                    "This document is already being processed."
                )

            return existing, False

        raise


# =====================================================
# PROCESS ONE PDF
# =====================================================

def process_document(
    filename: str,
    file_bytes: bytes,
    force_ocr: bool = False,
    password: Optional[str] = None
) -> Dict[str, Any]:
    """
    Process and persist one PDF.

    Processing stages:
    1. Validate PDF.
    2. Detect duplicates.
    3. Register or reuse document.
    4. Extract pages.
    5. Save page content.
    6. Generate RAG chunks.
    7. Generate embeddings.
    8. Build FAISS index.
    9. Save chunks and index.
    10. Update document status.
    """

    validate_pdf(
        filename,
        file_bytes
    )

    file_hash = calculate_file_hash(file_bytes)

    document, is_duplicate = register_or_reuse_document(
        filename=filename,
        file_hash=file_hash,
        file_bytes=file_bytes
    )

    document_id = document["id"]

    if is_duplicate:
        return {
            "success": True,
            "duplicate": True,
            "document_id": document_id,
            "filename": document["filename"],
            "status": document["status"],
            "message": "This document has already been processed."
        }

    file_path = Path(document["file_path"])

    try:

        # -------------------------------------------------
        # Ensure original PDF is available.
        # -------------------------------------------------

        if not file_path.exists():

            file_path = save_uploaded_pdf(
                filename,
                file_bytes
            )

            with database.get_connection() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET file_path = ?
                    WHERE id = ?
                    """,
                    (
                        str(file_path),
                        document_id
                    )
                )

        # -------------------------------------------------
        # Mark document as processing.
        # -------------------------------------------------

        database.update_document_status(
            document_id,
            "processing",
            error_message=None
        )

        # Remove any previous incomplete index.
        delete_faiss_index(document_id)

        # -------------------------------------------------
        # Extract PDF pages.
        # -------------------------------------------------

        pages = extract_pdf(
            pdf_file=file_path,
            source_name=filename,
            force_ocr=force_ocr,
            password=password
        )

        if not pages:
            raise ValueError(
                "No pages were extracted from the PDF."
            )

        # -------------------------------------------------
        # Attach document metadata to every page.
        # -------------------------------------------------

        for page in pages:
            page["source"] = filename
            page["document_id"] = document_id

        # -------------------------------------------------
        # Save extracted pages.
        # -------------------------------------------------

        database.save_document_pages(
            document_id,
            pages
        )

        # -------------------------------------------------
        # Create RAG chunks.
        # -------------------------------------------------

        chunks = split_text_into_chunks(pages)

        if not chunks:
            raise ValueError(
                "No usable text chunks were generated."
            )

        # -------------------------------------------------
        # Generate embeddings.
        # -------------------------------------------------

        model, embeddings = create_embeddings(chunks)

        # -------------------------------------------------
        # Build FAISS index.
        # -------------------------------------------------

        index = create_vector_store(embeddings)

        if index.ntotal != len(chunks):
            raise RuntimeError(
                "FAISS index size does not match chunk count."
            )

        # -------------------------------------------------
        # Attach stable metadata and vector positions.
        # -------------------------------------------------

        for index_number, chunk in enumerate(chunks):

            chunk["id"] = str(uuid.uuid4())

            chunk["document_id"] = document_id

            # FAISS uses zero-based sequential vector positions.
            chunk["embedding_id"] = index_number

            chunk["metadata"] = {
                "filename": filename,
                "page": chunk.get("page"),
                "document_id": document_id,
                "chunk_index": chunk.get("chunk_index"),
                "embedding_id": index_number
            }

        # -------------------------------------------------
        # Validate FAISS-to-SQLite mapping.
        # -------------------------------------------------

        embedding_ids = [
            chunk["embedding_id"]
            for chunk in chunks
        ]

        expected_ids = list(range(len(chunks)))

        if embedding_ids != expected_ids:
            raise RuntimeError(
                "Chunk embedding IDs do not match FAISS positions."
            )

        # -------------------------------------------------
        # Replace previous SQLite chunk records.
        # -------------------------------------------------

        with database.get_connection() as conn:
            conn.execute(
                """
                DELETE FROM document_chunks
                WHERE document_id = ?
                """,
                (document_id,)
            )

        database.save_document_chunks(
            document_id,
            chunks
        )

        # -------------------------------------------------
        # Save FAISS index.
        # -------------------------------------------------

        save_faiss_index(
            document_id,
            index
        )

        # -------------------------------------------------
        # Mark document as successfully processed.
        # -------------------------------------------------

        database.update_document_status(
            document_id,
            status="processed",
            page_count=len(pages)
        )

        return {
            "success": True,
            "duplicate": False,
            "document_id": document_id,
            "filename": filename,
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "status": "processed",
            "message": "Document processed successfully."
        }

    except Exception as exc:

        # Remove an incomplete vector index.
        try:
            delete_faiss_index(document_id)
        except Exception:
            pass

        # Preserve original PDF and database record for retry.
        try:
            database.update_document_status(
                document_id,
                status="failed",
                error_message=str(exc)
            )
        except Exception:
            pass

        raise RuntimeError(
            f"Failed to process '{filename}': {exc}"
        ) from exc


# =====================================================
# PROCESS MULTIPLE PDFS
# =====================================================

def process_multiple_documents(
    uploaded_files: List,
    force_ocr: bool = False
) -> List[Dict]:
    """
    Process multiple uploaded PDFs independently.

    One failed PDF does not stop other uploads.
    """

    results = []

    for uploaded_file in uploaded_files:

        filename = getattr(
            uploaded_file,
            "name",
            "uploaded_document.pdf"
        )

        try:
            file_bytes = uploaded_file.getvalue()

            result = process_document(
                filename=filename,
                file_bytes=file_bytes,
                force_ocr=force_ocr
            )

            results.append(result)

        except Exception as exc:
            results.append({
                "success": False,
                "filename": filename,
                "status": "failed",
                "error": str(exc)
            })

    return results


# =====================================================
# LOAD DOCUMENT CONTENT
# =====================================================

def load_document_chunks(
    document_id: str
) -> List[Dict]:
    """
    Load chunks from SQLite and normalize field names
    for compatibility with the RAG retrieval pipeline.
    """

    document = database.get_document(document_id)

    if not document:
        raise ValueError("Document does not exist.")

    stored_chunks = database.get_document_chunks(document_id)

    results = []

    for stored in stored_chunks:

        chunk = dict(stored)

        chunk["text"] = stored["chunk_text"]

        chunk["source"] = document["filename"]

        chunk["page"] = stored["page_number"]

        chunk["document_id"] = stored["document_id"]

        results.append(chunk)

    return results


# =====================================================
# DELETE DOCUMENT
# =====================================================

def remove_document(document_id: str):
    """
    Delete document database records and associated files.

    If file cleanup fails, report the orphaned file instead
    of silently ignoring the failure.
    """

    document = database.get_document(document_id)

    if not document:
        raise ValueError("Document does not exist.")

    file_path = Path(document["file_path"]).resolve()

    documents_root = DOCUMENTS_DIR.resolve()

    # Prevent deleting files outside managed document storage.
    if (
        file_path != documents_root
        and documents_root not in file_path.parents
    ):
        raise ValueError(
            "Document file path is outside the managed directory."
        )

    # Delete database record and dependent pages/chunks.
    database.delete_document(document_id)

    cleanup_errors = []

    # Remove FAISS index.
    try:
        delete_faiss_index(document_id)
    except Exception as exc:
        cleanup_errors.append(
            f"FAISS cleanup failed: {exc}"
        )

    # Remove original PDF.
    try:
        if file_path.exists():
            file_path.unlink()
    except Exception as exc:
        cleanup_errors.append(
            f"PDF cleanup failed: {exc}"
        )

    if cleanup_errors:
        raise RuntimeError(
            "Database record was deleted, but file cleanup was incomplete: "
            + "; ".join(cleanup_errors)
        )

    return True


# =====================================================
# LOAD DOCUMENT INDEX
# =====================================================

def load_document_index(document_id: str):
    """Load a FAISS index only for successfully processed documents."""

    document = database.get_document(document_id)

    if not document:
        raise ValueError("Document does not exist.")

    if document["status"] != "processed":
        raise ValueError(
            "Document has not been processed successfully."
        )

    return load_faiss_index(document_id)


# =====================================================
# INITIALIZE DOCUMENT STORAGE
# =====================================================

def initialize_document_manager():
    """Initialize document and index directories."""

    initialize_directories()
