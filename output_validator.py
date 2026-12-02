
import re


class OutputValidator:

    def __init__(
        self,
        max_repetition_ratio=0.25,
        max_answer_chars=2000,
        ngram_size=4
    ):

        if not 0 <= max_repetition_ratio <= 1:
            raise ValueError(
                "Invalid repetition threshold."
            )

        if max_answer_chars <= 0:
            raise ValueError(
                "Maximum answer length must be positive."
            )

        if ngram_size <= 0:
            raise ValueError(
                "N-gram size must be positive."
            )

        self.max_repetition_ratio = max_repetition_ratio

        self.max_answer_chars = max_answer_chars

        self.ngram_size = ngram_size

        self.refusal_phrases = {
            "not stated",
            "the document does not contain this information",
            "the context does not contain this information",
            "insufficient evidence in the document to answer this question"
        }


    # ======================================
    # NORMALISE TEXT
    # ======================================

    def normalise_text(self, text):

        text = text.lower()

        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip().rstrip(".!?")


    # ======================================
    # DETECT ABSTENTION
    # ======================================

    def is_abstention(self, answer):

        normalised = self.normalise_text(answer)

        return normalised in self.refusal_phrases


    # ======================================
    # CALCULATE REPETITION
    # ======================================

    def calculate_repetition_ratio(self, text):

        words = re.findall(
            r"\b\w+\b",
            text.lower()
        )

        n = self.ngram_size

        if len(words) < n:
            return 0.0

        ngrams = [
            tuple(words[i:i + n])
            for i in range(len(words) - n + 1)
        ]

        unique_ngrams = set(ngrams)

        return 1 - (
            len(unique_ngrams) / len(ngrams)
        )


    # ======================================
    # VALIDATE GENERATED ANSWER
    # ======================================

    def validate(
        self,
        answer,
        done_reason=None
    ):

        issues = []

        if not isinstance(answer, str):

            return {
                "valid": False,
                "abstained": False,
                "issues": [
                    "Answer must be a string."
                ],
                "repetition_ratio": 0.0,
                "answer_chars": 0
            }

        answer = answer.strip()

        if not answer:

            issues.append(
                "Empty answer."
            )

        if done_reason == "length":

            issues.append(
                "Answer reached the output token limit."
            )

        if len(answer) > self.max_answer_chars:

            issues.append(
                "Answer exceeds the character limit."
            )

        repetition_ratio = (
            self.calculate_repetition_ratio(answer)
        )

        if repetition_ratio > self.max_repetition_ratio:

            issues.append(
                "Excessive repetition detected."
            )

        abstained = self.is_abstention(answer)

        return {
            "valid": len(issues) == 0,
            "abstained": abstained,
            "issues": issues,
            "repetition_ratio": repetition_ratio,
            "answer_chars": len(answer)
        }
