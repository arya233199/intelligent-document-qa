import re
import unicodedata


class EvidenceCleaner:

    @staticmethod
    def clean(text):

        if not isinstance(text, str):
            raise TypeError("Evidence must be a string.")

        # Canonical Unicode normalisation.
        text = unicodedata.normalize("NFC", text)

        # Standardise line endings.
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Standardise unusual spaces.
        text = text.replace("\u00a0", " ")
        text = text.replace("\u202f", " ")

        # Remove soft hyphens.
        text = text.replace("\u00ad", "")

        # Remove unnecessary horizontal whitespace.
        # Preserve line breaks for segmentation.
        text = re.sub(r"[ \t]+", " ", text)

        # Remove whitespace around line breaks.
        text = re.sub(r" *\n *", "\n", text)

        # Reduce excessive blank lines.
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    @classmethod
    def flatten(cls, text):

        cleaned = cls.clean(text)

        return re.sub(
            r"\s+",
            " ",
            cleaned
        ).strip()

    @classmethod
    def clean_chunk(cls, chunk):

        required_fields = [
            "chunk_id",
            "source",
            "page_number",
            "text"
        ]

        for field in required_fields:
            if field not in chunk:
                raise ValueError(
                    f"Missing chunk field: {field}"
                )

        return {
            **chunk,
            "original_text": chunk["text"],
            "text": cls.clean(chunk["text"])
        }