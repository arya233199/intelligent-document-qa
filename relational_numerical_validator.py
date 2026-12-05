import re

from decimal import Decimal
from evidence_cleaner import EvidenceCleaner

class RelationalNumericalValidator:

    SUBJECTS = {
        "multimodal_cnn": (
            r"\b(?:multimodal CNN|"
            r"multimodal model|"
            r"multimodal satellite classification model|"
            r"fusion model|fusion CNN)\b"
        ),
        "rgb_baseline": (
            r"\b(?:RGB baseline|"
            r"RGB baseline model|"
            r"RGB model)\b"
        )
    }

    PERCENTAGE = r"(\d+(?:\.\d+)?)\s*%"

    COUNT = r"(\d+(?:,\d{3})*)(\+)?"

    UNSAFE_CONTEXT = re.compile(
        r"\b(?:not|never|approximately|"
        r"about|around|estimated|"
        r"possibly|might|may|"
        r"expected|target|projected|"
        r"between|less than|more than|"
        r"at least|at most|if)\b",
        re.IGNORECASE
    )

    def normalise_number(self, value):

        return str(
            Decimal(
                value.replace(",", "")
            ).normalize()
        )

    def create_fact(
        self,
        subject,
        predicate,
        value,
        unit,
        qualifier,
        evidence_text
    ):

        return {
            "subject": subject,
            "predicate": predicate,
            "value": self.normalise_number(value),
            "unit": unit,
            "qualifier": qualifier,
            "evidence_text": evidence_text
        }

    def extract_facts(self, text):

        text = EvidenceCleaner.flatten(text)

        facts = []

        # Avoid assigning definite values to
        # negated, hypothetical or approximate claims.

        if self.UNSAFE_CONTEXT.search(text):
            return facts

        for subject, subject_pattern in (
            self.SUBJECTS.items()
        ):

            patterns = [
                (
                    subject_pattern
                    + r"\s+(?:model\s+)?"
                    + r"(?:achieved|achieving|"
                    + r"obtained|recorded|"
                    + r"reached|scored)\s+"
                    + r"(?:an?\s+)?"
                    + self.PERCENTAGE
                ),
                (
                    subject_pattern
                    + r"\s+accuracy\s*"
                    + r"(?:was|is|of|:|=)\s*"
                    + self.PERCENTAGE
                ),
                (
                    self.PERCENTAGE
                    + r"\s+(?:accuracy\s+)?"
                    + subject_pattern
                )
            ]

            for pattern in patterns:

                for match in re.finditer(
                    pattern,
                    text,
                    flags=re.IGNORECASE
                ):

                    facts.append(
                        self.create_fact(
                            subject=subject,
                            predicate="accuracy",
                            value=match.group(1),
                            unit="%",
                            qualifier="exact",
                            evidence_text=match.group(0)
                        )
                    )

        # Extract defect counts.

        defect_pattern = (
            r"\b(?:logged|reported|identified)\s+"
            + self.COUNT
            + r"\s+(?:software\s+)?defects?\b"
        )

        for match in re.finditer(
            defect_pattern,
            text,
            flags=re.IGNORECASE
        ):

            qualifier = (
                "lower_bound"
                if match.group(2)
                else "exact"
            )

            facts.append(
                self.create_fact(
                    subject="defects",
                    predicate="count",
                    value=match.group(1),
                    unit="count",
                    qualifier=qualifier,
                    evidence_text=match.group(0)
                )
            )

        # Extract test execution counts.

        test_pattern = (
            r"\bexecuted\s+"
            + self.COUNT
            + r"\s+(?:functional\s+)?"
            + r"tests?(?:\s+cases?)?\b"
        )

        for match in re.finditer(
            test_pattern,
            text,
            flags=re.IGNORECASE
        ):

            qualifier = (
                "lower_bound"
                if match.group(2)
                else "exact"
            )

            facts.append(
                self.create_fact(
                    subject="tests",
                    predicate="count",
                    value=match.group(1),
                    unit="count",
                    qualifier=qualifier,
                    evidence_text=match.group(0)
                )
            )

        return self.deduplicate(facts)

    def fact_key(self, fact):

        return (
            fact["subject"],
            fact["predicate"],
            fact["value"],
            fact["unit"],
            fact["qualifier"]
        )

    def relationship_key(self, fact):

        return (
            fact["subject"],
            fact["predicate"],
            fact["unit"]
        )

    def deduplicate(self, facts):

        unique = {}

        for fact in facts:

            key = self.fact_key(fact)

            if key not in unique:
                unique[key] = fact

        return list(unique.values())

    def compare_facts(self, claim, evidence):

        if (
            self.relationship_key(claim)
            != self.relationship_key(evidence)
        ):
            return "unrelated"

        claim_value = Decimal(claim["value"])

        evidence_value = Decimal(
            evidence["value"]
        )

        claim_qualifier = claim["qualifier"]

        evidence_qualifier = evidence["qualifier"]

        if (
            claim_qualifier == "exact"
            and evidence_qualifier == "exact"
        ):

            if claim_value == evidence_value:
                return "supported"

            return "contradicted"

        if (
            claim_qualifier == "lower_bound"
            and evidence_qualifier == "lower_bound"
        ):

            if evidence_value >= claim_value:
                return "supported"

            return "unknown"

        if (
            claim_qualifier == "lower_bound"
            and evidence_qualifier == "exact"
        ):

            if evidence_value >= claim_value:
                return "supported"

            return "contradicted"

        if (
            claim_qualifier == "exact"
            and evidence_qualifier == "lower_bound"
        ):

            if claim_value < evidence_value:
                return "contradicted"

            return "unknown"

        return "unknown"

    def validate(self, answer, evidence_units):

        if not isinstance(answer, str):
            raise TypeError(
                "Answer must be a string."
            )

        if not answer.strip():
            raise ValueError(
                "Answer cannot be empty."
            )

        if isinstance(evidence_units, str):

            evidence_units = [
                {
                    "evidence_id": "raw_evidence",
                    "text": evidence_units
                }
            ]

        if not isinstance(
            evidence_units,
            (list, tuple)
        ):
            raise TypeError(
                "Evidence must be text or a list."
            )

        claim_facts = self.extract_facts(answer)

        evidence_facts = []

        for unit in evidence_units:

            facts = self.extract_facts(
                unit["text"]
            )

            for fact in facts:

                evidence_facts.append({
                    **fact,
                    "evidence_id": unit.get(
                        "evidence_id"
                    ),
                    "chunk_ids": unit.get(
                        "chunk_ids",
                        []
                    )
                })

        result = {
            "applicable": bool(claim_facts),
            "valid": None,
            "status": "not_applicable",
            "claim_facts": claim_facts,
            "evidence_facts": evidence_facts,
            "decisions": [],
            "issues": []
        }

        if not claim_facts:
            return result

        for claim in claim_facts:

            supported = []

            contradicted = []

            for evidence in evidence_facts:

                decision = self.compare_facts(
                    claim,
                    evidence
                )

                if decision == "supported":
                    supported.append(evidence)

                elif decision == "contradicted":
                    contradicted.append(evidence)

            if supported and contradicted:

                status = "conflicting_evidence"

            elif contradicted:

                status = "contradicted"

            elif supported:

                status = "supported"

            else:

                status = "unknown"

            result["decisions"].append({
                "claim": claim,
                "status": status,
                "supporting_evidence": supported,
                "contradicting_evidence": contradicted
            })

            if status != "supported":

                result["issues"].append(
                    f"{claim['subject']} "
                    f"{claim['predicate']} "
                    f"{claim['value']} "
                    f"{claim['unit']}: {status}"
                )

        statuses = [
            decision["status"]
            for decision in result["decisions"]
        ]

        if "conflicting_evidence" in statuses:

            result["valid"] = None
            result["status"] = "conflicting_evidence"

        elif "contradicted" in statuses:

            result["valid"] = False
            result["status"] = "contradicted"

        elif "unknown" in statuses:

            result["valid"] = None
            result["status"] = "unknown"

        else:

            result["valid"] = True
            result["status"] = "supported"

        return result