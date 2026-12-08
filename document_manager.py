import hashlib
import json
import shutil
import uuid

from pathlib import Path
from datetime import datetime, timezone

class DocumentManager:

    def __init__(self, storage_dir="storage/documents"):

        self.storage_dir = Path(storage_dir)

        self.files_dir = self.storage_dir / "files"

        self.registry_path = (
            self.storage_dir / "registry.json"
        )

        self.files_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.documents = self.load_registry()

    def load_registry(self):

        if not self.registry_path.exists():
            return {}

        with open(
            self.registry_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def save_registry(self):

        temporary_path = (
            self.registry_path.with_suffix(".tmp")
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                indent=4
            )

        temporary_path.replace(
            self.registry_path
        )

    def calculate_hash(self, file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for block in iter(
                lambda: file.read(65536),
                b""
            ):

                sha256.update(block)

        return sha256.hexdigest()

    def add_document(self, file_path):

        file_path = Path(file_path)

        if not file_path.is_file():

            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        if file_path.suffix.lower() != ".pdf":

            raise ValueError(
                "Only PDF documents are supported."
            )

        with open(file_path, "rb") as file:

            if file.read(5) != b"%PDF-":

                raise ValueError(
                    "Invalid PDF file header."
                )

        file_hash = self.calculate_hash(
            file_path
        )

        for document in self.documents.values():

            if document["sha256"] == file_hash:

                return {
                    "status": "duplicate",
                    "document": document.copy()
                }

        document_id = uuid.uuid4().hex

        stored_path = (
            self.files_dir / f"{document_id}.pdf"
        )

        shutil.copy2(
            file_path,
            stored_path
        )

        document = {
            "document_id": document_id,
            "filename": file_path.name,
            "stored_path": str(stored_path.resolve()),
            "sha256": file_hash,
            "size_bytes": stored_path.stat().st_size,
            "uploaded_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        self.documents[document_id] = document

        try:

            self.save_registry()

        except Exception:

            self.documents.pop(document_id)

            stored_path.unlink(missing_ok=True)

            raise

        return {
            "status": "added",
            "document": document.copy()
        }

    def list_documents(self):

        return [
            document.copy()
            for document in self.documents.values()
        ]

    def get_document(self, document_id):

        if document_id not in self.documents:

            raise KeyError(
                "Document not found."
            )

        return self.documents[document_id].copy()

    def delete_document(self, document_id):

        document = self.get_document(document_id)

        stored_path = Path(
            document["stored_path"]
        )

        del self.documents[document_id]

        try:

            self.save_registry()

        except Exception:

            self.documents[document_id] = document

            raise

        stored_path.unlink(missing_ok=True)

        return {
            "status": "deleted",
            "document_id": document_id
        }

    def count(self):

        return len(self.documents)