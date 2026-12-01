
import pymupdf
from pathlib import Path


def extract_pdf_text(pdf_path):

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {pdf_path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    with pymupdf.open(path) as document:

        if not document.is_pdf:
            raise ValueError("The file is not a valid PDF.")

        if document.needs_pass:
            raise ValueError("The PDF is password protected.")

        for page in document:

            text = page.get_text(sort=True).strip()

            if not text:
                continue

            page_data = {
                "source": path.name,
                "page_number": page.number + 1,
                "text": text
            }

            pages.append(page_data)

    if not pages:
        raise ValueError("No extractable text found in the PDF.")

    return pages
