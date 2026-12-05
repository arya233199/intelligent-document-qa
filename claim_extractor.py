import re

from evidence_cleaner import EvidenceCleaner
from evidence_segmenter import EvidenceSegmenter
from abstention_detector import AbstentionDetector


class ClaimExtractor:

    LIST_PATTERNS = [
        (
            r"the candidate(?:'s)? programming "
            r"languages (?:include|are)\s*:?\s*(.+)",
            "The candidate knows {item}."
        ),
        (
            r"the candidate knows "
            r"(?:the following programming languages"
            r"\s*:\s*)?(.+)",
            "The candidate knows {item}."
        ),
        (
            r"programming languages\s*:\s*(.+)",
            "The candidate knows {item}."
        )
    ]

    UNSAFE_LIST_PATTERN = re.compile(
        r"\b(?:not|never|except|only|without|"
        r"either|neither|or|but|although|"
        r"if|unless|may|might|possibly)\b",
        re.IGNORECASE
    )

    def __init__(self):

        self.cleaner = EvidenceCleaner()

        self.segmenter = EvidenceSegmenter(
            min_words=1
        )

        self.abstention_detector = (
            AbstentionDetector()
        )

    def detect_question_type(self, question):

        question = question.lower()

        patterns = {
            "programming_languages": (
                r"\bprogramming languages?\b"
                r"|\bcoding languages?\b"
            ),
            "database": (
                r"\bdatabases?\b"
            ),
            "numerical": (
                r"\bhow many\b|\bhow much\b"
                r"|\baccuracy\b|\bpercentage\b"
            ),
            "education": (
                r"\bqualification\b|\bdegree\b"
            ),
            "organisation": (
                r"\buniversity\b|\bcompany\b"
                r"|\bemployer\b"
            )
        }

        for question_type, pattern in patterns.items():

            if re.search(pattern, question):
                return question_type

        return "general"

    def split_list(self, text):

        text = text.strip().rstrip(".")

        # Avoid splitting statements where doing
        # so could change their meaning.
        if self.UNSAFE_LIST_PATTERN.search(text):
            return None

        if re.search(r"[!?;:()\n]", text):
            return None

        items = re.split(
            r",\s*|\s+\band\b\s+",
            text,
            flags=re.IGNORECASE
        )

        cleaned = []

        for item in items:

            item = item.strip()

            item = re.sub(
                r"^and\s+",
                "",
                item,
                flags=re.IGNORECASE
            )

            if not item:
                continue

            # Restrict extraction to short,
            # entity-like list items.
            if not re.fullmatch(
                r"[\w+#./ -]+",
                item
            ):
                return None

            if len(item.split()) > 4:
                return None

            cleaned.append(item)

        return cleaned or None

    def extract_list_claims(self, sentence):

        for pattern, template in self.LIST_PATTERNS:

            match = re.fullmatch(
                pattern,
                sentence.strip(),
                flags=re.IGNORECASE
            )

            if match is None:
                continue

            items = self.split_list(
                match.group(1)
            )

            if items is None:
                return None

            return [
                {
                    "text": template.format(
                        item=item
                    ),
                    "entity": item,
                    "kind": "entity_claim"
                }
                for item in items
            ]

        return None

    def create_claim(
        self,
        text,
        kind,
        original_text,
        entity=None
    ):

        return {
            "text": text,
            "kind": kind,
            "entity": entity,
            "original_text": original_text
        }

    def deduplicate(self, claims):

        unique = {}

        for claim in claims:

            key = self.cleaner.flatten(
                claim["text"]
            )

            if key not in unique:
                unique[key] = claim

        return list(unique.values())

    def extract(self, question, answer):

        if not isinstance(question, str):
            raise TypeError(
                "Question must be a string."
            )

        if not isinstance(answer, str):
            raise TypeError(
                "Answer must be a string."
            )

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        if not answer.strip():
            raise ValueError(
                "Answer cannot be empty."
            )

        cleaned_answer = self.cleaner.flatten(
            answer
        )

        question_type = self.detect_question_type(
            question
        )

        abstention = (
            self.abstention_detector.detect(
                cleaned_answer
            )
        )

        result = {
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "abstained": abstention["abstained"],
            "requires_review": False,
            "claims": [],
            "claim_count": 0
        }

        if abstention["abstained"]:
            return result

        if abstention["possible_abstention"]:

            result["requires_review"] = True

            return result

        claims = []

        # Only decompose recognised list structures.
        # Preserve other answers intact until we have
        # a reliable method for resolving context.

        extracted = None

        if question_type == "programming_languages":

            extracted = self.extract_list_claims(
                cleaned_answer
            )

        if extracted:

            for item in extracted:

                claims.append(
                    self.create_claim(
                        text=item["text"],
                        kind=item["kind"],
                        entity=item["entity"],
                        original_text=cleaned_answer
                    )
                )

        else:

            claims.append(
                self.create_claim(
                    text=cleaned_answer,
                    kind="statement",
                    original_text=cleaned_answer
                )
            )

        claims = self.deduplicate(claims)

        for index, claim in enumerate(
            claims,
            start=1
        ):

            claim["claim_id"] = (
                f"claim_{index}"
            )

        result["claims"] = claims
        result["claim_count"] = len(claims)

        return result