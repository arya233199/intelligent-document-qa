
class ContextBuilder:

    def __init__(
        self,
        max_context_chars=4000
    ):

        if max_context_chars <= 0:

            raise ValueError(
                "Context limit must be positive."
            )

        self.max_context_chars = max_context_chars


    # ======================================
    # FORMAT INDIVIDUAL CHUNK
    # ======================================

    def format_chunk(self, chunk, source_id):

        return (
            f"[Source {source_id}]\n"
            f"Document: {chunk['source']}\n"
            f"Page: {chunk['page_number']}\n"
            f"Content: {chunk['text'].strip()}"
        )


    # ======================================
    # BUILD CONTEXT
    # ======================================

    def build(self, retrieved_chunks):

        context_blocks = []

        sources = []

        seen_chunks = set()

        current_length = 0

        for chunk in retrieved_chunks:

            required_fields = {
                "chunk_id",
                "source",
                "page_number",
                "text"
            }

            if not required_fields.issubset(chunk):

                raise ValueError(
                    "Chunk is missing required fields."
                )

            chunk_id = chunk["chunk_id"]

            text = chunk["text"].strip()

            # Skip empty chunks

            if not text:

                continue

            # Skip duplicate chunks

            if chunk_id in seen_chunks:

                continue

            source_id = len(sources) + 1

            block = self.format_chunk(
                chunk,
                source_id
            )

            separator_length = (
                2 if context_blocks else 0
            )

            additional_length = (
                len(block) + separator_length
            )

            # Enforce context budget

            if (
                current_length + additional_length
                > self.max_context_chars
            ):

                continue

            context_blocks.append(block)

            seen_chunks.add(chunk_id)

            current_length += additional_length

            sources.append({
                "source_id": source_id,
                "chunk_id": chunk_id,
                "document": chunk["source"],
                "page_number": chunk["page_number"],
                "similarity": chunk.get("similarity"),
                "text": text
            })

        context = "\n\n".join(context_blocks)

        return {
            "context": context,
            "sources": sources,
            "chunks_used": len(sources),
            "context_chars": len(context),
            "context_words": len(context.split())
        }
