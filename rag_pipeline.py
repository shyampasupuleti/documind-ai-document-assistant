
"""
Universal RAG Pipeline

Responsibilities:
1. Sentence-aware text chunking
2. Page and document metadata preservation
3. Sentence Transformer embeddings
4. FAISS vector indexing
5. Semantic retrieval
6. Source and document-level filtering
7. Stable FAISS-to-chunk mapping
"""

import re

from functools import lru_cache
from typing import List, Dict, Optional

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# =====================================================
# CONFIGURATION
# =====================================================

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DEFAULT_CHUNK_SIZE = 160

DEFAULT_CHUNK_OVERLAP = 30

DEFAULT_TOP_K = 5

EMBEDDING_BATCH_SIZE = 32

NORMALIZATION_TOLERANCE = 1e-3


# =====================================================
# 1. LOAD EMBEDDING MODEL
# =====================================================

@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """
    Load and reuse the embedding model.

    The model is cached so it is not repeatedly loaded
    for every uploaded document or user question.
    """

    return SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )


# =====================================================
# 2. SENTENCE SPLITTING
# =====================================================

def protect_abbreviations(text: str):
    """
    Protect common abbreviations from sentence splitting.

    Original capitalization is preserved.
    """

    protected_values = {}

    patterns = [
        r"\b(?:e\.g|i\.e)\.",
        r"\b(?:Mr|Mrs|Ms|Dr|Prof|Inc|Ltd|vs|etc|Jr|Sr|St|No)\.",
        r"\b[A-Za-z]\.(?=\s+[A-Z])"
    ]

    for pattern in patterns:

        def replace_match(match):

            token = (
                f"ZXQABBR{len(protected_values)}ZXQ"
            )

            protected_values[token] = match.group(0)

            return token

        text = re.sub(
            pattern,
            replace_match,
            text,
            flags=re.IGNORECASE
        )

    return text, protected_values


def restore_abbreviations(
    text: str,
    protected_values: Dict[str, str]
) -> str:
    """Restore original abbreviation text."""

    for token, original in protected_values.items():

        text = text.replace(
            token,
            original
        )

    return text


def split_into_sentences(
    text: str
) -> List[str]:
    """
    Lightweight sentence splitter.

    Protects common abbreviations and preserves paragraph
    boundaries.

    This is not a full linguistic sentence tokenizer.
    """

    if not isinstance(text, str) or not text.strip():
        return []

    text = text.replace(
        "\r\n",
        "\n"
    ).replace(
        "\r",
        "\n"
    )

    paragraphs = re.split(
        r"\n\s*\n",
        text
    )

    sentences = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        protected_text, protected_values = (
            protect_abbreviations(paragraph)
        )

        parts = re.split(
            r"(?<=[.!?])\s+",
            protected_text
        )

        for part in parts:

            part = part.strip()

            if not part:
                continue

            part = restore_abbreviations(
                part,
                protected_values
            )

            sentences.append(part)

    return sentences


# =====================================================
# 3. CHUNK HELPERS
# =====================================================

def create_chunk(
    words: List[str],
    source: str,
    page_number,
    chunk_index: int,
    document_id: Optional[str] = None
) -> Dict:
    """Create a standardized RAG chunk."""

    return {
        "text": " ".join(words),
        "source": source,
        "page": page_number,
        "chunk_index": chunk_index,
        "document_id": document_id
    }


def get_overlap_words(
    words: List[str],
    overlap: int
) -> List[str]:
    """Return the final overlap words from a chunk."""

    if overlap <= 0:
        return []

    return words[-overlap:]


def split_long_sentence(
    words: List[str],
    chunk_size: int,
    overlap: int
) -> List[List[str]]:
    """
    Split an oversized sentence into overlapping windows.

    Every resulting window is at most chunk_size words.
    """

    if not words:
        return []

    if len(words) <= chunk_size:
        return [words]

    result = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        result.append(
            words[start:end]
        )

        if end >= len(words):
            break

        start = end - overlap

    return result


# =====================================================
# 4. CREATE CHUNKS
# =====================================================

def split_text_into_chunks(
    pages: List[Dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Dict]:
    """
    Convert extracted pages into sentence-aware chunks.

    Pages are chunked independently to preserve page citations.

    Expected page fields:
        text
        source
        page
        document_id

    Returned chunk fields:
        text
        source
        page
        chunk_index
        document_id
    """

    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError(
            "Chunk size must be a positive integer."
        )

    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError(
            "Overlap must be non-negative and smaller "
            "than chunk size."
        )

    if not isinstance(pages, list):
        raise TypeError(
            "Pages must be provided as a list."
        )

    if not pages:
        return []

    chunks = []

    for page_data in pages:

        if not isinstance(page_data, dict):
            raise TypeError(
                "Every page must be a dictionary."
            )

        text = page_data.get(
            "text",
            ""
        )

        if not isinstance(text, str):
            raise TypeError(
                "Page text must be a string."
            )

        text = text.strip()

        # Blank pages do not generate embeddings.
        if not text:
            continue

        source = page_data.get(
            "source",
            "Unknown document"
        )

        page_number = page_data.get("page")

        document_id = page_data.get(
            "document_id"
        )

        sentences = split_into_sentences(text)

        current_words = []

        chunk_index = 0

        for sentence in sentences:

            words = sentence.split()

            if not words:
                continue

            # -------------------------------------------------
            # Handle sentences larger than the chunk size.
            # -------------------------------------------------

            if len(words) > chunk_size:

                if current_words:

                    chunks.append(
                        create_chunk(
                            current_words,
                            source,
                            page_number,
                            chunk_index,
                            document_id
                        )
                    )

                    chunk_index += 1

                    current_words = []

                windows = split_long_sentence(
                    words,
                    chunk_size,
                    overlap
                )

                for window in windows:

                    chunks.append(
                        create_chunk(
                            window,
                            source,
                            page_number,
                            chunk_index,
                            document_id
                        )
                    )

                    chunk_index += 1

                continue

            # -------------------------------------------------
            # Flush current chunk when next sentence will not fit.
            # -------------------------------------------------

            if (
                current_words
                and len(current_words) + len(words) > chunk_size
            ):

                chunks.append(
                    create_chunk(
                        current_words,
                        source,
                        page_number,
                        chunk_index,
                        document_id
                    )
                )

                chunk_index += 1

                # Keep overlap without exceeding chunk_size.
                overlap_size = min(
                    overlap,
                    chunk_size - len(words)
                )

                current_words = get_overlap_words(
                    current_words,
                    overlap_size
                )

            current_words.extend(words)

        # -------------------------------------------------
        # Save remaining words from this page.
        # -------------------------------------------------

        if current_words:

            chunks.append(
                create_chunk(
                    current_words,
                    source,
                    page_number,
                    chunk_index,
                    document_id
                )
            )

    return chunks


# =====================================================
# 5. GENERATE EMBEDDINGS
# =====================================================

def create_embeddings(
    chunks: List[Dict],
    model: Optional[SentenceTransformer] = None
):
    """
    Generate normalized float32 sentence embeddings.

    Returns:
        model
        embeddings
    """

    if not chunks:
        raise ValueError(
            "Cannot generate embeddings for empty chunks."
        )

    if model is None:
        model = load_embedding_model()

    texts = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError(
                "Every chunk must be a dictionary."
            )

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Every chunk must contain non-empty text."
            )

        texts.append(text)

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embedding output must be a 2D matrix."
        )

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    if embeddings.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain invalid numerical values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if np.any(norms == 0):
        raise ValueError(
            "One or more embeddings have zero magnitude."
        )

    if not np.allclose(
        norms,
        1.0,
        atol=NORMALIZATION_TOLERANCE
    ):
        raise ValueError(
            "Embedding vectors are not normalized."
        )

    return model, embeddings


# =====================================================
# 6. CREATE FAISS INDEX
# =====================================================

def create_vector_store(
    embeddings: np.ndarray
):
    """
    Create a FAISS inner-product index.

    Since embeddings are normalized, inner product
    represents cosine similarity.
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D matrix."
        )

    if (
        embeddings.shape[0] == 0
        or embeddings.shape[1] == 0
    ):
        raise ValueError(
            "Cannot create an index from empty embeddings."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain invalid numerical values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=NORMALIZATION_TOLERANCE
    ):
        raise ValueError(
            "Embeddings must be normalized before indexing."
        )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    if index.ntotal != embeddings.shape[0]:
        raise RuntimeError(
            "FAISS index size does not match embedding count."
        )

    return index


# =====================================================
# 7. VALIDATE RETRIEVAL INPUTS
# =====================================================

def validate_retrieval_mapping(
    index,
    chunks: List[Dict]
):
    """
    Validate the relationship between FAISS positions
    and the corresponding chunk metadata.
    """

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and chunk metadata are out of sync."
        )

    for position, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise TypeError(
                "Every retrieval chunk must be a dictionary."
            )

        embedding_id = chunk.get("embedding_id")

        if embedding_id is not None:

            if embedding_id != position:
                raise ValueError(
                    "Chunk embedding_id does not match its "
                    "FAISS vector position."
                )


# =====================================================
# 8. SEARCH SIMILAR CHUNKS
# =====================================================

def search_similar_chunks(
    query: str,
    embedding_model: SentenceTransformer,
    index,
    chunks: List[Dict],
    top_k: int = DEFAULT_TOP_K,
    source_filter: Optional[List[str]] = None,
    document_id_filter: Optional[List[str]] = None
) -> List[Dict]:
    """
    Retrieve semantically relevant chunks.

    FAISS vector positions must match chunk list positions.

    Optional filters:
        source_filter
        document_id_filter
    """

    if not isinstance(query, str) or not query.strip():
        return []

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError(
            "top_k must be a positive integer."
        )

    if source_filter is not None:

        if not isinstance(source_filter, list):
            raise TypeError(
                "source_filter must be a list."
            )

        if any(
            not isinstance(item, str)
            for item in source_filter
        ):
            raise TypeError(
                "Source filter values must be strings."
            )

        if not source_filter:
            return []

    if document_id_filter is not None:

        if not isinstance(document_id_filter, list):
            raise TypeError(
                "document_id_filter must be a list."
            )

        if any(
            not isinstance(item, str)
            for item in document_id_filter
        ):
            raise TypeError(
                "Document ID filter values must be strings."
            )

        if not document_id_filter:
            return []

    if index.ntotal == 0 or not chunks:
        return []

    validate_retrieval_mapping(
        index,
        chunks
    )

    # -------------------------------------------------
    # Generate query embedding.
    # -------------------------------------------------

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if (
        query_embedding.ndim != 2
        or query_embedding.shape[0] != 1
    ):
        raise ValueError(
            "Query embedding must contain exactly one vector."
        )

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match FAISS index."
        )

    if not np.isfinite(query_embedding).all():
        raise ValueError(
            "Query embedding contains invalid values."
        )

    query_norm = np.linalg.norm(
        query_embedding,
        axis=1
    )[0]

    if not np.isclose(
        query_norm,
        1.0,
        atol=NORMALIZATION_TOLERANCE
    ):
        raise ValueError(
            "Query embedding must be normalized."
        )

    # -------------------------------------------------
    # Search candidates.
    # -------------------------------------------------

    if source_filter is not None or document_id_filter is not None:

        search_count = index.ntotal

    else:

        search_count = min(
            top_k,
            index.ntotal
        )

    scores, indices = index.search(
        query_embedding,
        search_count
    )

    # -------------------------------------------------
    # Apply metadata filters.
    # -------------------------------------------------

    results = []

    for rank, vector_id in enumerate(indices[0]):

        if vector_id < 0:
            continue

        vector_id = int(vector_id)

        if vector_id >= len(chunks):
            continue

        chunk = chunks[vector_id]

        if (
            source_filter is not None
            and chunk.get("source") not in source_filter
        ):
            continue

        if (
            document_id_filter is not None
            and chunk.get("document_id") not in document_id_filter
        ):
            continue

        result = chunk.copy()

        result["score"] = float(
            scores[0][rank]
        )

        result["retrieval_rank"] = len(results) + 1

        result["faiss_id"] = vector_id

        results.append(result)

        if len(results) >= top_k:
            break

    return results


# =====================================================
# 9. BUILD COMPLETE RAG INDEX
# =====================================================

def build_rag_index(
    pages: List[Dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> Dict:
    """
    Build a complete RAG index.

    Steps:
        1. Create chunks.
        2. Generate embeddings.
        3. Build FAISS index.
        4. Assign sequential vector positions.

    Returns:
        model
        embeddings
        index
        chunks
    """

    chunks = split_text_into_chunks(
        pages,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        raise ValueError(
            "No usable text chunks were created."
        )

    model, embeddings = create_embeddings(
        chunks
    )

    index = create_vector_store(
        embeddings
    )

    # Maintain explicit vector-to-chunk mapping.
    for position, chunk in enumerate(chunks):

        chunk["embedding_id"] = position

    validate_retrieval_mapping(
        index,
        chunks
    )

    return {
        "model": model,
        "embeddings": embeddings,
        "index": index,
        "chunks": chunks
    }
