import re

from evidence_cleaner import EvidenceCleaner


class EvidenceSegmenter:

    BULLET_PATTERN = re.compile(
        r"[•▪●◦]"
    )

    ABBREVIATIONS = {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "e.g.",
        "i.e.",
        "etc.",
        "m.sc.",
        "b.sc.",
        "b.tech.",
        "m.tech.",
        "pvt.",
        "ltd.",
        "inc.",
        "ph.d."
    }

    SECTION_HEADINGS = {
        "education",
        "experience",
        "work experience",
        "professional experience",
        "projects",
        "technical skills",
        "skills",
        "certifications",
        "professional summary",
        "summary"
    }

    def __init__(self, min_words=3):

        if min_words < 1:
            raise ValueError(
                "min_words must be positive."
            )

        self.min_words = min_words

    def split_sentences(self, text):

        segments = []
        start = 0

        pattern = re.compile(
            r"[.!?](?=\s|$)"
        )

        for match in pattern.finditer(text):

            end = match.end()

            current = text[start:end].strip()

            words = current.lower().split()

            if not words:
                continue

            last_word = words[-1]

            if last_word in self.ABBREVIATIONS:
                continue

            if re.fullmatch(
                r"[a-z]\.",
                last_word
            ):
                continue

            segments.append(current)
            start = end

        remaining = text[start:].strip()

        if remaining:
            segments.append(remaining)

        return segments

    def is_heading(self, text):

        cleaned = text.strip().rstrip(":")
        lowered = cleaned.lower()

        if lowered in self.SECTION_HEADINGS:
            return True

        # Explicit short labels ending in a colon.
        if (
            text.endswith(":")
            and len(cleaned.split()) <= 10
        ):
            return True

        # Short role or project headings containing
        # a year and a recognised heading structure.
        has_year = bool(
            re.search(r"\b(?:19|20)\d{2}\b", text)
        )

        has_separator = bool(
            re.search(r"[–—|]", text)
        )

        if (
            has_year
            and has_separator
            and len(text.split()) <= 18
            and not text.endswith(".")
        ):
            return True

        return False

    def segment(self, text):

        cleaned = EvidenceCleaner.clean(text)

        # Preserve explicit bullet boundaries.
        cleaned = self.BULLET_PATTERN.sub(
            "\n",
            cleaned
        )

        blocks = [
            block.strip()
            for block in cleaned.splitlines()
            if block.strip()
        ]

        segments = []

        current_heading = None

        for block in blocks:

            if self.is_heading(block):

                current_heading = block

                segments.append({
                    "text": block,
                    "heading": None,
                    "kind": "heading"
                })

                continue

            sentences = self.split_sentences(block)

            for sentence in sentences:

                sentence = sentence.strip()

                if (
                    len(sentence.split())
                    < self.min_words
                ):
                    continue

                segments.append({
                    "text": sentence,
                    "heading": current_heading,
                    "kind": "content"
                })

        return segments