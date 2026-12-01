
def chunk_text(text, chunk_size=100, overlap=20):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be between 0 and chunk size - 1."
        )

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


def chunk_documents(pages, chunk_size=100, overlap=20):

    all_chunks = []

    for page in pages:

        text_chunks = chunk_text(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, text_chunk in enumerate(text_chunks, start=1):

            chunk_data = {
                "chunk_id": f"{page['source']}_p{page['page_number']}_c{index}",
                "source": page["source"],
                "page_number": page["page_number"],
                "text": text_chunk,
                "word_count": len(text_chunk.split())
            }

            all_chunks.append(chunk_data)

    return all_chunks


if __name__ == "__main__":

    sample_text = (
        "Python is a programming language used for "
        "artificial intelligence machine learning "
        "and data science"
    )

    chunks = chunk_text(
        sample_text,
        chunk_size=5,
        overlap=2
    )

    for index, chunk in enumerate(chunks, start=1):

        print(f"Chunk {index}: {chunk}")
