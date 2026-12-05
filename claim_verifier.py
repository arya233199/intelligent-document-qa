import re

from category_validator import CategoryValidator
from numerical_validator import NumericalValidator

from relational_numerical_validator import (
    RelationalNumericalValidator
)


class ClaimVerifier:

    def __init__(
        self,
        nli_engine,
        entailment_threshold=0.80,
        contradiction_threshold=0.80,
        max_evidence_units=5
    ):

        if not 0 <= entailment_threshold <= 1:
            raise ValueError("Invalid entailment threshold.")

        if not 0 <= contradiction_threshold <= 1:
            raise ValueError("Invalid contradiction threshold.")

        if max_evidence_units < 1:
            raise ValueError("Invalid evidence limit.")

        self.nli_engine = nli_engine

        self.entailment_threshold = entailment_threshold

        self.contradiction_threshold = (
            contradiction_threshold
        )

        self.max_evidence_units = max_evidence_units

        self.category_validator = CategoryValidator()

        self.numerical_validator = NumericalValidator()

        self.relational_validator = (
            RelationalNumericalValidator()
        )

    def tokenise(self, text):

        return set(
            re.findall(
                r"[\w+#]+",
                text.lower()
            )
        )

    def select_evidence(self, claim, evidence_units):

        claim_tokens = self.tokenise(claim["text"])

        stop_words = {
            "the", "a", "an", "is", "was",
            "of", "in", "and", "to", "candidate"
        }

        claim_tokens -= stop_words

        ranked = []

        for index, unit in enumerate(evidence_units):

            evidence_tokens = self.tokenise(
                unit["text"]
            )

            overlap = len(
                claim_tokens & evidence_tokens
            )

            score = overlap / max(
                len(claim_tokens),
                1
            )

            ranked.append(
                (score, index, unit)
            )

        ranked.sort(
            key=lambda item: (-item[0], item[1])
        )

        selected = []

        seen = set()

        for score, index, unit in ranked:

            text = unit["text"].strip()

            if not text or text in seen:
                continue

            if score <= 0:
                continue

            seen.add(text)

            selected.append(unit)

            if len(selected) >= self.max_evidence_units:
                break

        return selected

    def create_result(
        self,
        claim,
        status,
        method,
        reason,
        evidence=None,
        predictions=None,
        nli_pairs=0
    ):

        return {
            "claim": claim,
            "status": status,
            "supported": status == "supported",
            "method": method,
            "reason": reason,
            "evidence": evidence or [],
            "predictions": predictions or [],
            "nli_pairs": nli_pairs
        }

    def find_explicit_language_evidence(
        self,
        entity,
        evidence_units
    ):

        pattern = re.compile(
            r"\b(?:programming languages|programming)"
            r"\s*:\s*"
            r"([^\n•▪]+)",
            re.IGNORECASE
        )

        entity_pattern = re.compile(
            r"(?<![\w+#])"
            + re.escape(entity)
            + r"(?![\w+#])",
            re.IGNORECASE
        )

        matches = []

        for unit in evidence_units:

            for match in pattern.finditer(
                unit["text"]
            ):

                section = match.group(1)

                # Stop at the next recognised
                # technical skills section.

                section = re.split(
                    r"\b(?:Generative AI|Retrieval & ML|"
                    r"Cloud & DevOps|Testing & Quality|"
                    r"Data & Operations|Frameworks|"
                    r"Tools|Databases|Experience|"
                    r"Projects|Education)\s*:?",
                    section,
                    maxsplit=1,
                    flags=re.IGNORECASE
                )[0]

                if re.search(
                    r"\b(?:not|never|except|without|"
                    r"possibly|may|might|or|but|"
                    r"learning|beginner|planned)\b",
                    section,
                    re.IGNORECASE
                ):
                    continue

                items = re.split(
                    r",\s*|\s+and\s+",
                    section
                )

                for item in items:

                    item = item.strip().rstrip(".")

                    if entity_pattern.fullmatch(item):

                        matches.append(unit)

                        break

        return matches

    def verify(
        self,
        question,
        claim,
        evidence_units
    ):

        answer = claim["text"]

        evidence_text = "\n".join(
            unit["text"]
            for unit in evidence_units
        )

        if not evidence_text.strip():

            return self.create_result(
                claim,
                "unknown",
                "evidence_check",
                "No evidence available."
            )

        # 1. Category validation for extracted
        # programming-language entities.

        if claim["kind"] == "entity_claim":

            category = self.category_validator.validate(
                question=question,
                answer=answer,
                evidence=evidence_text
            )

            if not category["valid"]:

                return self.create_result(
                    claim,
                    "rejected",
                    "category_validation",
                    "; ".join(category["issues"])
                )

        # 2. Relational numerical verification.

        relational = self.relational_validator.validate(
            answer,
            evidence_units
        )

        if relational["status"] in {
            "contradicted",
            "conflicting_evidence"
        }:

            return self.create_result(
                claim,
                relational["status"],
                "relational_validation",
                "; ".join(relational["issues"]),
                evidence=relational["decisions"]
            )

        if (
            relational["applicable"]
            and relational["status"] == "unknown"
        ):

            return self.create_result(
                claim,
                "unknown",
                "relational_validation",
                "Numerical relationship not established.",
                evidence=relational["decisions"]
            )

        # 3. Check numerical values when relational
        # validation cannot interpret the answer.

        if not relational["applicable"]:

            numerical = self.numerical_validator.validate(
                answer,
                evidence_text
            )

            if not numerical["valid"]:

                return self.create_result(
                    claim,
                    "unknown",
                    "numerical_validation",
                    "; ".join(numerical["issues"])
                )

        # 4. Explicit structured language evidence.

        if (
            claim["kind"] == "entity_claim"
            and claim.get("entity")
        ):

            entity = claim["entity"]

            known_languages = (
                self.category_validator.TAXONOMY[
                    "programming_languages"
                ]
            )

            if entity.lower() in known_languages:

                explicit = (
                    self.find_explicit_language_evidence(
                        entity,
                        evidence_units
                    )
                )

                if explicit:

                    return self.create_result(
                        claim,
                        "supported",
                        "structured_evidence",
                        "Language explicitly listed.",
                        evidence=explicit
                    )

        # 5. Adaptive evidence selection.

        selected = self.select_evidence(
            claim,
            evidence_units
        )

        if not selected:

            return self.create_result(
                claim,
                "unknown",
                "evidence_selection",
                "No relevant evidence units selected."
            )

        # 6. Batched NLI verification.

        pairs = [
            (unit["text"], answer)
            for unit in selected
        ]

        predictions = self.nli_engine.predict_batch(
            pairs
        )

        if len(predictions) != len(selected):

            raise RuntimeError(
                "Unexpected NLI prediction count."
            )

        records = []

        supporting = []

        contradicting = []

        for unit, prediction in zip(
            selected,
            predictions
        ):

            records.append({
                "evidence_id": unit.get("evidence_id"),
                **prediction
            })

            if (
                prediction["label"] == "entailment"
                and prediction["entailment"]
                >= self.entailment_threshold
            ):

                supporting.append(unit)

            if (
                prediction["label"] == "contradiction"
                and prediction["contradiction"]
                >= self.contradiction_threshold
            ):

                contradicting.append(unit)

        if supporting and contradicting:

            status = "conflicting_evidence"

            reason = (
                "NLI detected support and contradiction."
            )

        elif contradicting:

            status = "contradicted"

            reason = (
                "NLI detected contradictory evidence."
            )

        elif supporting:

            status = "supported"

            reason = (
                "NLI detected supporting evidence."
            )

        else:

            status = "unknown"

            reason = (
                "Insufficient entailment confidence."
            )

        return self.create_result(
            claim,
            status,
            "nli",
            reason,
            evidence=supporting + contradicting,
            predictions=records,
            nli_pairs=len(pairs)
        )