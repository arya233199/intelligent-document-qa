from pathlib import Path

from document_manager import DocumentManager
from document_indexer import DocumentIndexer

def main():

    manager = DocumentManager()

    indexer = DocumentIndexer(
        document_manager=manager,
        chunk_size=50,
        overlap=10
    )

    print("=" * 60)
    print("MULTI-DOCUMENT INGESTION")
    print("=" * 60)

    pdf_files = sorted(
        Path("data").glob("*.pdf")
    )

    if not pdf_files:

        print("No PDFs found in data directory.")

        return

    for file_path in pdf_files:

        result = manager.add_document(
            file_path
        )

        print("\nFile:", file_path.name)

        print("Status:", result["status"])

        print(
            "Document ID:",
            result["document"]["document_id"]
        )

    print("\nREGISTERED DOCUMENTS")

    for document in manager.list_documents():

        print(
            document["filename"],
            "|",
            document["document_id"]
        )

    chunks = indexer.index_all_documents()

    print("\nINDEXING SUMMARY")

    print("Total documents:", manager.count())

    print("Total chunks:", len(chunks))

    for document in manager.list_documents():

        selected = indexer.filter_chunks(
            chunks,
            [document["document_id"]]
        )

        print(
            document["filename"],
            "| Chunks:",
            len(selected)
        )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids)), (
        "Duplicate chunk IDs detected."
    )

    duplicate = manager.add_document(
        pdf_files[0]
    )

    assert duplicate["status"] == "duplicate"

    print("\nDuplicate detection: PASSED")

    print("Unique chunk IDs: PASSED")

    print("\nSAMPLE CHUNKS")

    for chunk in chunks[:3]:

        print("\nDocument:", chunk["source"])

        print("Document ID:", chunk["document_id"])

        print("Chunk ID:", chunk["chunk_id"])

        print("Page:", chunk["page_number"])

        print("Text:", chunk["text"][:150])

    print("\nMULTI-DOCUMENT DEMO COMPLETE")

if __name__ == "__main__":

    main()