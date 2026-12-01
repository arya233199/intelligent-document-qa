
from pathlib import Path

from tempfile import TemporaryDirectory

from cache_manager import (
    create_manifest,
    save_manifest,
    load_manifest,
    validate_cache
)


def run_tests():

    with TemporaryDirectory() as temp_dir:

        directory = Path(temp_dir)

        document = directory / "sample.txt"

        document.write_text(
            "Python, SQL and Machine Learning",
            encoding="utf-8"
        )

        manifest_path = (
            directory / "manifest.json"
        )

        config = {

            "pdf_path": document,

            "chunk_size": 50,

            "overlap": 10,

            "model_name": "all-MiniLM-L6-v2",

            "embedding_dimension": 384,

            "index_type": "FlatIP"

        }

        original = create_manifest(**config)


        # TEST 1: Missing manifest

        saved = load_manifest(manifest_path)

        valid, reasons = validate_cache(
            saved,
            original
        )

        assert valid is False

        print("TEST 1 PASSED: Missing manifest")


        # TEST 2: Save and load

        save_manifest(
            original,
            manifest_path
        )

        saved = load_manifest(manifest_path)

        assert saved == original

        print("TEST 2 PASSED: Save and load")


        # TEST 3: Matching configuration

        current = create_manifest(**config)

        valid, reasons = validate_cache(
            saved,
            current
        )

        assert valid is True

        assert reasons == []

        print("TEST 3 PASSED: Cache hit")


        # TEST 4: Changed chunk size

        changed = create_manifest(
            **{
                **config,
                "chunk_size": 100
            }
        )

        valid, reasons = validate_cache(
            saved,
            changed
        )

        assert valid is False

        assert any(
            "chunk_size changed" in reason
            for reason in reasons
        )

        print("TEST 4 PASSED: Chunk size changed")


        # TEST 5: Changed embedding model

        changed = create_manifest(
            **{
                **config,
                "model_name": "all-mpnet-base-v2",
                "embedding_dimension": 768
            }
        )

        valid, reasons = validate_cache(
            saved,
            changed
        )

        assert valid is False

        assert len(reasons) == 2

        print("TEST 5 PASSED: Model changed")


        # TEST 6: Changed document

        document.write_text(
            "Python, SQL, Machine Learning and RAG",
            encoding="utf-8"
        )

        changed = create_manifest(**config)

        valid, reasons = validate_cache(
            saved,
            changed
        )

        assert valid is False

        assert any(
            "document_hash changed" in reason
            for reason in reasons
        )

        print("TEST 6 PASSED: Document changed")


        # TEST 7: Corrupted manifest

        manifest_path.write_text(
            "INVALID JSON",
            encoding="utf-8"
        )

        corrupted = load_manifest(
            manifest_path
        )

        assert corrupted is None

        valid, reasons = validate_cache(
            corrupted,
            original
        )

        assert valid is False

        print("TEST 7 PASSED: Corrupted manifest")


        # TEST 8: Missing required field

        incomplete = original.copy()

        del incomplete["model_name"]

        valid, reasons = validate_cache(
            incomplete,
            original
        )

        assert valid is False

        print("TEST 8 PASSED: Missing field")


        # TEST 9: Changed schema version

        outdated = original.copy()

        outdated["schema_version"] = 0

        valid, reasons = validate_cache(
            outdated,
            original
        )

        assert valid is False

        print("TEST 9 PASSED: Schema version changed")


        # TEST 10: Changed normalisation

        changed = original.copy()

        changed["normalised"] = False

        valid, reasons = validate_cache(
            original,
            changed
        )

        assert valid is False

        print("TEST 10 PASSED: Normalisation changed")


    print("\nAll 10 cache manager tests passed!")


if __name__ == "__main__":

    run_tests()
