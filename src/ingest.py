
from pathlib import Path
import pymupdf


PROJECT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_DIR / "data" / "research_paper.pdf"


import re


def clean_page_text(text):
    """Normalize PDF line breaks while preserving paragraph boundaries."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path):
    """Return the text and page number for each PDF page."""
    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_page_text(page.get_text("text", sort=False))

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def split_into_chunks(text, chunk_size=800, overlap=100):
    """Split text into overlapping chunks without cutting mid-sentence."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Split into paragraphs first, then sentences
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units = []
    for para in paragraphs:
        single_line = re.sub(r"\s*\n\s*", " ", para)
        sentences = re.split(r"(?<=[.!?])\s+", single_line)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) <= chunk_size:
                if sentence:
                    units.append(sentence)
            else:
                # Fallback: split oversized sentences on word boundaries
                words = sentence.split()
                current = ""
                for word in words:
                    candidate = f"{current} {word}".strip() if current else word
                    if len(candidate) <= chunk_size:
                        current = candidate
                    else:
                        if current:
                            units.append(current)
                        current = word
                if current:
                    units.append(current)

    chunks = []
    current_units = []
    current_len = 0

    for unit in units:
        added_len = len(unit) + (1 if current_units else 0)
        if current_len + added_len <= chunk_size:
            current_units.append(unit)
            current_len += added_len
        else:
            if current_units:
                chunks.append(" ".join(current_units))

            # Build overlap from trailing units of the previous chunk
            overlap_units = []
            overlap_len = 0
            for prev in reversed(current_units):
                step_len = len(prev) + (1 if overlap_units else 0)
                if overlap_len + step_len <= overlap:
                    overlap_units.insert(0, prev)
                    overlap_len += step_len
                else:
                    break

            current_units = overlap_units + [unit]
            current_len = len(" ".join(current_units))

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks

def ingest_pdf(pdf_path, source_name=None):
    """Extract a PDF and create chunks with source and page metadata."""
    pdf_path = Path(pdf_path)
    display_name = source_name or pdf_path.name
    pages = extract_pdf_pages(pdf_path)
    all_chunks = []

    for page in pages:
        page_chunks = split_into_chunks(page["text"])

        for chunk_index, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "text": chunk_text,
                "page": page["page"],
                "chunk_index": chunk_index,
                "source": display_name
            })

    return all_chunks





def main():
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        return

    chunks = ingest_pdf(PDF_PATH)

    print(f"Total chunks created: {len(chunks)}")

    for chunk in chunks[:3]:
        print(f"\nPage: {chunk['page']}")
        print(f"Chunk: {chunk['chunk_index']}")
        print(chunk["text"][:300])


if __name__ == "__main__":
    main()
