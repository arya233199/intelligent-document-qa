
from pathlib import Path

from tempfile import TemporaryDirectory

from document_hash import calculate_file_hash


def run_tests():

    with TemporaryDirectory() as temp_dir:

        directory = Path(temp_dir)

        file_a = directory / "original.txt"

        file_b = directory / "copy.txt"

        # Create two identical files
        file_a.write_bytes(b"Python and SQL")

        file_b.write_bytes(b"Python and SQL")

        original_hash = calculate_file_hash(
            file_a
        )

        copy_hash = calculate_file_hash(
            file_b
        )

        # TEST 1: Identical content
        assert original_hash == copy_hash

        print("TEST 1 PASSED: Identical files")

        # TEST 2: Modified content
        file_b.write_bytes(
            b"Python, SQL and RAG"
        )

        modified_hash = calculate_file_hash(
            file_b
        )

        assert original_hash != modified_hash

        print("TEST 2 PASSED: Modified file")

        # TEST 3: Renamed file
        renamed_file = directory / "renamed.txt"

        file_a.rename(renamed_file)

        renamed_hash = calculate_file_hash(
            renamed_file
        )

        assert original_hash == renamed_hash

        print("TEST 3 PASSED: Renamed file")

        # TEST 4: Different block sizes
        small_block_hash = calculate_file_hash(
            renamed_file,
            block_size=4
        )

        large_block_hash = calculate_file_hash(
            renamed_file,
            block_size=65536
        )

        assert small_block_hash == large_block_hash

        assert small_block_hash == original_hash

        print("TEST 4 PASSED: Different block sizes")

    print("\nAll hashing tests passed!")


if __name__ == "__main__":

    run_tests()
