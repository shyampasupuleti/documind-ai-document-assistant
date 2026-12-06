import pymupdf
from pathlib import Path

source_pdf = Path("data/documents/sample.pdf")
output_pdf = Path("data/documents/scanned_sample.pdf")

if not source_pdf.exists():
    raise FileNotFoundError(f"PDF not found: {source_pdf}")

source = pymupdf.open(source_pdf)
scanned = pymupdf.open()

for page in source:
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(2, 2),
        alpha=False
    )

    image_bytes = pix.tobytes("png")

    new_page = scanned.new_page(
        width=page.rect.width,
        height=page.rect.height
    )

    new_page.insert_image(
        new_page.rect,
        stream=image_bytes
    )

scanned.save(output_pdf)

source.close()
scanned.close()

print(f"Scanned-style PDF created: {output_pdf}")