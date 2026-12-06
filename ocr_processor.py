
"""
Universal PDF Text Extraction with OCR Fallback.

Supports:
- Text-based PDFs
- Scanned/image-based PDFs
- Mixed PDFs
- Multiple PDFs
- Page-level source metadata
- Optional password-protected PDFs
- OCR diagnostics
- Configurable Tesseract installation
"""

import os
import re

from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Union
from io import BytesIO
from functools import lru_cache

import pymupdf
import pytesseract

from PIL import (
    Image,
    ImageOps,
    ImageEnhance
)


# =====================================================
# CONFIGURATION
# =====================================================

TESSERACT_PATH = os.getenv(
    "TESSERACT_PATH",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

OCR_LANGUAGE = os.getenv(
    "OCR_LANGUAGE",
    "eng"
)

OCR_DPI = int(
    os.getenv("OCR_DPI", "250")
)

MIN_TEXT_CHARACTERS = 40

OCR_CONFIG = "--oem 3 --psm 3"


# Configure Tesseract executable.
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# =====================================================
# 1. VALIDATE CONFIGURATION
# =====================================================

def validate_ocr_configuration():
    """Validate OCR configuration values."""

    if OCR_DPI < 72 or OCR_DPI > 600:
        raise ValueError(
            "OCR_DPI must be between 72 and 600."
        )

    if not OCR_LANGUAGE.strip():
        raise ValueError(
            "OCR_LANGUAGE cannot be empty."
        )


# =====================================================
# 2. VALIDATE TESSERACT
# =====================================================

@lru_cache(maxsize=1)
def validate_ocr_engine() -> bool:
    """
    Verify that Tesseract is installed and accessible.

    The result is cached to avoid repeatedly checking
    the executable during PDF processing.
    """

    validate_ocr_configuration()

    try:

        pytesseract.get_tesseract_version()

        installed_languages = pytesseract.get_languages(
            config=""
        )

        requested_languages = OCR_LANGUAGE.split("+")

        missing_languages = [
            language
            for language in requested_languages
            if language not in installed_languages
        ]

        if missing_languages:
            raise RuntimeError(
                "Missing Tesseract language data: "
                + ", ".join(missing_languages)
            )

        return True

    except Exception as exc:

        raise RuntimeError(
            f"Tesseract OCR is unavailable or incorrectly configured: {exc}"
        ) from exc


# =====================================================
# 3. CLEAN EXTRACTED TEXT
# =====================================================

def clean_extracted_text(text: str) -> str:
    """
    Normalize extracted PDF/OCR text while preserving
    paragraph boundaries.
    """

    if not text:
        return ""

    text = text.replace("\x00", " ")

    text = text.replace("\u00a0", " ")

    text = text.replace("\r\n", "\n")

    text = text.replace("\r", "\n")

    lines = []

    for line in text.split("\n"):

        line = " ".join(line.split())

        lines.append(line)

    text = "\n".join(lines)

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# =====================================================
# 4. PREPROCESS PAGE IMAGE FOR OCR
# =====================================================

def preprocess_image(
    image: Image.Image
) -> Image.Image:
    """
    Improve image quality before OCR.
    """

    image = ImageOps.grayscale(image)

    image = ImageEnhance.Contrast(
        image
    ).enhance(1.5)

    image = ImageEnhance.Sharpness(
        image
    ).enhance(1.5)

    return image


# =====================================================
# 5. RENDER PDF PAGE AS IMAGE
# =====================================================

def render_page_for_ocr(
    page: pymupdf.Page,
    dpi: int = OCR_DPI
) -> Image.Image:
    """
    Render a PDF page into a PIL image.
    """

    if dpi < 72 or dpi > 600:
        raise ValueError(
            "OCR rendering DPI must be between 72 and 600."
        )

    scale = dpi / 72

    matrix = pymupdf.Matrix(
        scale,
        scale
    )

    pixmap = page.get_pixmap(
        matrix=matrix,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    image = Image.open(
        BytesIO(
            pixmap.tobytes("png")
        )
    )

    return image


# =====================================================
# 6. EXTRACT TEXT USING OCR
# =====================================================

def extract_page_with_ocr(
    page: pymupdf.Page,
    language: str = OCR_LANGUAGE,
    dpi: int = OCR_DPI
) -> str:
    """
    Extract text from a scanned PDF page using Tesseract.
    """

    validate_ocr_engine()

    if not language or not language.strip():
        raise ValueError(
            "OCR language cannot be empty."
        )

    image = render_page_for_ocr(
        page,
        dpi
    )

    try:

        processed_image = preprocess_image(
            image
        )

        text = pytesseract.image_to_string(
            processed_image,
            lang=language,
            config=OCR_CONFIG
        )

        return clean_extracted_text(text)

    finally:

        image.close()


# =====================================================
# 7. EXTRACT ONE PAGE
# =====================================================

def extract_page(
    page: pymupdf.Page,
    page_number: int,
    source_name: str,
    force_ocr: bool = False
) -> Dict:
    """
    Extract text from one PDF page.

    Normal mode:
        Extract native text first.
        Use OCR when native text is insufficient.

    Force OCR mode:
        Use OCR regardless of native text availability.

    OCR failures are recorded in ocr_error when native
    text can still be preserved.
    """

    native_text = ""

    if not force_ocr:

        native_text = page.get_text(
            "text",
            sort=True
        )

        native_text = clean_extracted_text(
            native_text
        )

    extracted_text = native_text

    extraction_method = "native_text"

    ocr_error = None

    should_use_ocr = (
        force_ocr
        or len(native_text) < MIN_TEXT_CHARACTERS
    )

    if should_use_ocr:

        try:

            ocr_text = extract_page_with_ocr(
                page=page
            )

            if force_ocr:

                extracted_text = ocr_text

                extraction_method = "ocr"

            elif len(ocr_text) > len(native_text):

                extracted_text = ocr_text

                extraction_method = "ocr"

        except Exception as exc:

            ocr_error = str(exc)

            if force_ocr:

                raise RuntimeError(
                    f"OCR failed on page {page_number} "
                    f"of '{source_name}': {exc}"
                ) from exc

            # In normal mode, preserve available native text.
            extracted_text = native_text

            extraction_method = "native_text"

    extracted_text = clean_extracted_text(
        extracted_text
    )

    return {
        "text": extracted_text,
        "source": source_name,
        "page": page_number,
        "extraction_method": extraction_method,
        "character_count": len(extracted_text),
        "ocr_error": ocr_error
    }


# =====================================================
# 8. OPEN PDF
# =====================================================

def open_pdf_document(
    pdf_file: Union[str, Path, BinaryIO, bytes, bytearray],
    password: Optional[str] = None
):
    """
    Open a PDF from a filesystem path, byte sequence,
    or binary file object.

    Supports optional password authentication.
    """

    if isinstance(pdf_file, (str, Path)):

        document = pymupdf.open(
            str(pdf_file)
        )

    elif isinstance(pdf_file, (bytes, bytearray)):

        document = pymupdf.open(
            stream=bytes(pdf_file),
            filetype="pdf"
        )

    else:

        if not hasattr(pdf_file, "read"):
            raise TypeError(
                "PDF input must be a path, bytes, or binary file."
            )

        if not hasattr(pdf_file, "seek"):
            raise TypeError(
                "PDF file object must support seeking."
            )

        pdf_file.seek(0)

        pdf_bytes = pdf_file.read()

        document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

    if document.needs_pass:

        if not password:
            document.close()

            raise ValueError(
                "PDF is password protected. A password is required."
            )

        authentication_result = document.authenticate(
            password
        )

        if not authentication_result:
            document.close()

            raise ValueError(
                "Incorrect PDF password."
            )

    return document


# =====================================================
# 9. EXTRACT COMPLETE PDF
# =====================================================

def extract_pdf(
    pdf_file: Union[str, Path, BinaryIO, bytes, bytearray],
    source_name: Optional[str] = None,
    force_ocr: bool = False,
    password: Optional[str] = None
) -> List[Dict]:
    """
    Extract every page from a PDF.

    Returns page-level dictionaries containing:
    - text
    - source
    - page
    - extraction_method
    - character_count
    - ocr_error

    Blank pages are preserved so page numbering and
    document page counts remain accurate.
    """

    if source_name is None:

        if isinstance(pdf_file, (str, Path)):

            source_name = Path(pdf_file).name

        else:

            source_name = getattr(
                pdf_file,
                "name",
                "uploaded_document.pdf"
            )

    document = None

    try:

        document = open_pdf_document(
            pdf_file=pdf_file,
            password=password
        )

        if document.page_count == 0:
            raise ValueError(
                "PDF contains no pages."
            )

        pages = []

        for page_index in range(document.page_count):

            page = document.load_page(
                page_index
            )

            page_data = extract_page(
                page=page,
                page_number=page_index + 1,
                source_name=source_name,
                force_ocr=force_ocr
            )

            pages.append(page_data)

        if not any(page["text"] for page in pages):

            ocr_errors = [
                page["ocr_error"]
                for page in pages
                if page.get("ocr_error")
            ]

            if ocr_errors:

                raise ValueError(
                    "No readable text was extracted. "
                    "OCR errors: " + "; ".join(ocr_errors[:3])
                )

            raise ValueError(
                f"No readable text found in '{source_name}'."
            )

        return pages

    except Exception as exc:

        raise RuntimeError(
            f"Failed to process PDF '{source_name}': {exc}"
        ) from exc

    finally:

        if document is not None:
            document.close()


# =====================================================
# 10. EXTRACT MULTIPLE PDFS
# =====================================================

def extract_multiple_pdfs(
    pdf_files: List,
    force_ocr: bool = False,
    continue_on_error: bool = False
) -> List[Dict]:
    """
    Extract pages from multiple PDFs.

    Each page retains its source filename and page number.

    By default, an error stops processing.
    With continue_on_error=True, failed files are recorded
    in the returned list's errors attribute.
    """

    all_pages = []

    errors = []

    for pdf_file in pdf_files:

        source_name = getattr(
            pdf_file,
            "name",
            "uploaded_document.pdf"
        )

        try:

            pages = extract_pdf(
                pdf_file=pdf_file,
                source_name=source_name,
                force_ocr=force_ocr
            )

            all_pages.extend(pages)

        except Exception as exc:

            if not continue_on_error:
                raise

            errors.append({
                "filename": source_name,
                "error": str(exc)
            })

    # Preserve the familiar list return type while
    # exposing per-file errors when requested.
    all_pages_with_errors = ExtractionResults(all_pages)

    all_pages_with_errors.errors = errors

    return all_pages_with_errors


# =====================================================
# 11. EXTRACTION RESULTS
# =====================================================

class ExtractionResults(list):
    """List of extracted pages with optional file errors."""

    def __init__(self, pages=None):
        super().__init__(pages or [])

        self.errors = []


# =====================================================
# 12. PUBLIC VALIDATION HELPER
# =====================================================

def get_ocr_status() -> Dict:
    """
    Return OCR engine availability information.

    Useful for displaying OCR configuration in the UI.
    """

    try:

        validate_ocr_engine()

        return {
            "available": True,
            "tesseract_path": TESSERACT_PATH,
            "language": OCR_LANGUAGE,
            "dpi": OCR_DPI,
            "message": "OCR engine is available."
        }

    except Exception as exc:

        return {
            "available": False,
            "tesseract_path": TESSERACT_PATH,
            "language": OCR_LANGUAGE,
            "dpi": OCR_DPI,
            "message": str(exc)
        }
