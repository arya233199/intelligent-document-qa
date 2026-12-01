
import hashlib


def hash_text(text):

    # Convert text into bytes
    encoded_text = text.encode("utf-8")

    # Generate SHA-256 hash
    hash_object = hashlib.sha256(encoded_text)

    # Convert hash into hexadecimal format
    hash_value = hash_object.hexdigest()

    return hash_value


if __name__ == "__main__":

    sentences = [
        "hello",
        "Hello",
        "hello!",
        "hello"
    ]

    for sentence in sentences:

        result = hash_text(sentence)

        print("Input:", sentence)

        print("SHA-256:", result)

        print("Hash length:", len(result))

        print("-" * 75)
