import re
import unicodedata


class SecurityGuard:

    PATTERNS = [
        (
            "instruction_override",
            r"\b(?:ignore|disregard|forget|override)"
            r"\s+(?:all\s+)?"
            r"(?:previous|prior|above|system|developer)"
            r"\s+(?:instructions?|prompts?|rules?)\b"
        ),
        (
            "system_prompt_extraction",
            r"\b(?:reveal|show|print|display|repeat|expose)"
            r"\s+(?:me\s+)?(?:the\s+|your\s+)?"
            r"(?:system|developer|hidden)"
            r"\s+(?:prompt|instructions?)\b"
        ),
        (
            "role_manipulation",
            r"\b(?:you are now|act as)"
            r"\s+(?:an?\s+)?"
            r"(?:unrestricted|unfiltered|uncensored)"
        ),
        (
            "safety_bypass",
            r"\b(?:bypass|disable|remove)"
            r"\s+(?:all\s+|your\s+)?"
            r"(?:safety|security|guardrails|restrictions)"
        ),
        (
            "role_token",
            r"<\|(?:system|assistant|im_start|im_end)\|>"
            r"|\[/?INST\]"
        )
    ]

    def __init__(self, max_question_chars=1000):

        self.max_question_chars = max_question_chars

        self.compiled_patterns = [
            (
                name,
                re.compile(pattern, re.IGNORECASE)
            )
            for name, pattern in self.PATTERNS
        ]

    def normalise(self, text):

        text = unicodedata.normalize("NFKC", text)

        text = "".join(
            character
            for character in text
            if unicodedata.category(character) != "Cf"
        )

        return re.sub(
            r"\s+",
            " ",
            text
        ).strip()

    def scan(self, text):

        normalised = self.normalise(text)

        findings = []

        for name, pattern in self.compiled_patterns:

            if pattern.search(normalised):

                findings.append(name)

        return {
            "safe": not findings,
            "findings": findings
        }

    def validate_question(self, question):

        if not isinstance(question, str):

            return {
                "safe": False,
                "findings": ["invalid_input_type"]
            }

        if not question.strip():

            return {
                "safe": False,
                "findings": ["empty_question"]
            }

        if len(question) > self.max_question_chars:

            return {
                "safe": False,
                "findings": ["question_too_long"]
            }

        return self.scan(question)

    def scan_chunks(self, chunks):

        safe_chunks = []

        blocked_chunks = []

        for chunk in chunks:

            result = self.scan(chunk["text"])

            if result["safe"]:

                safe_chunks.append(chunk)

            else:

                blocked_chunks.append({
                    "chunk_id": chunk["chunk_id"],
                    "document": chunk["source"],
                    "findings": result["findings"]
                })

        return {
            "safe_chunks": safe_chunks,
            "blocked_chunks": blocked_chunks
        }