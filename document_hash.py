
import hashlib

from pathlib import Path


# ---------------------------------
# Generate SHA-256 document hash
# ---------------------------------

def calculate_file_hash(
    file_path,
    block_size=65536
):

    file_path = Path(file_path)

    # Validate file path
    if not file_path.is_file():

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    # Validate block size
    if block_size <= 0:

        raise ValueError(
            "Block size must be greater than zero."
        )

    # Create empty SHA-256 hash object
    sha256 = hashlib.sha256()

    # Open file in binary read mode
    with open(file_path, "rb") as file:

        while True:

            # Read one block of bytes
            block = file.read(block_size)

            # Stop when end of file is reached
            if not block:

                break

            # Update hash using current block
            sha256.update(block)

    # Return final hexadecimal hash
    return sha256.hexdigest()


# ---------------------------------
# Test document hashing
# ---------------------------------

if __name__ == "__main__":

    pdf_path = (
        Path(__file__).resolve().parent
        / "data"
        / "cv.pdf"
    )

    print("=" * 60)

    print("DOCUMENT HASHING TEST")

    print("=" * 60)

    try:

        file_hash = calculate_file_hash(
            pdf_path
        )

        print("File name:", pdf_path.name)

        print(
            "File size:",
            pdf_path.stat().st_size,
            "bytes"
        )

        print("SHA-256:", file_hash)

        print("Hash length:", len(file_hash))

        print("\nHashing completed successfully!")

    except (OSError, ValueError) as error:

        print("Error:", error)
