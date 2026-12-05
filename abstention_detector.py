
import re


class AbstentionDetector:

    EXACT_PHRASES = {
        "not stated",
        "not specified",
        "not mentioned",
        "insufficient evidence",
        "insufficient information",
        "unknown",
        "the document does not contain this information",
        "the context does not contain this information",
        "insufficient evidence in the document to answer this question"
    }

    PATTERNS = [

        r"\b(?:the\s+)?(?:provided\s+)?"
        r"(?:context|document|evidence|information)"
        r"(?:\s+provided)?\s+"
        r"(?:does not|doesn't|doesn’t)\s+"
        r"(?:mention|state|specify|contain|provide)\b",

        r"\bthere is (?:no|insufficient) "
        r"(?:information|evidence)\b",

        r"\b(?:cannot|can not|can't) "
        r"(?:determine|answer|establish)\b",

        r"\b(?:it is|it's) not "
        r"(?:stated|specified|mentioned)\b"

    ]


    def normalise(self, text):

        if not isinstance(text, str):

            raise TypeError(
                "Answer must be a string."
            )

        text = text.lower().strip()

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip(
            " .!?\"'`"
        )


    def detect(self, answer):

        normalised = self.normalise(
            answer
        )

        if normalised in self.EXACT_PHRASES:

            return {
                "abstained": True,
                "possible_abstention": True,
                "method": "exact_match",
                "normalised_answer": "Not stated."
            }

        matched_patterns = [

            pattern

            for pattern in self.PATTERNS

            if re.search(
                pattern,
                normalised
            )

        ]

        if matched_patterns:

            return {
                "abstained": False,
                "possible_abstention": True,
                "method": "pattern_match",
                "normalised_answer": answer.strip(),
                "matched_patterns": matched_patterns
            }

        return {
            "abstained": False,
            "possible_abstention": False,
            "method": None,
            "normalised_answer": answer.strip()
        }
