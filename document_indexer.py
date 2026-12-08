from pdf_loader import extract_pdf_text
from chunker import chunk_documents

class DocumentIndexer:

    def __init__(
        self,
        document_manager,
        chunk_size=50,
        overlap=10
    ):

        self.document_manager = document_manager

        self.chunk_size = chunk_size

        self.overlap = overlap

    def index_document(self, document_id):

        document = (
            self.document_manager.get_document(
                document_id
            )
        )

        pages = extract_pdf_text(
            document["stored_path"]
        )

        chunks = chunk_documents(
            pages,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        indexed_chunks = []

        for chunk in chunks:

            indexed_chunk = {
                **chunk,
                "original_chunk_id": chunk["chunk_id"],
                "chunk_id": (
                    f"{document_id}_{chunk['chunk_id']}"
                ),
                "document_id": document_id,
                "source": document["filename"],
                "document_hash": document["sha256"]
            }

            indexed_chunks.append(
                indexed_chunk
            )

        return indexed_chunks

    def index_all_documents(self):

        all_chunks = []

        for document in (
            self.document_manager.list_documents()
        ):

            chunks = self.index_document(
                document["document_id"]
            )

            all_chunks.extend(chunks)

        return all_chunks

    def filter_chunks(
        self,
        chunks,
        document_ids=None
    ):

        if document_ids is None:

            return chunks

        allowed_ids = set(document_ids)

        return [
            chunk
            for chunk in chunks
            if chunk["document_id"] in allowed_ids
        ]