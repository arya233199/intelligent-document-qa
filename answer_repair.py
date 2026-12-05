class AnswerRepair:

    def __init__(self, min_retained_ratio=0.50):

        if not 0 < min_retained_ratio <= 1:

            raise ValueError(
                "Invalid retained claim ratio."
            )

        self.min_retained_ratio = min_retained_ratio

    def format_entities(self, entities):

        if len(entities) == 1:

            return entities[0] + "."

        if len(entities) == 2:

            return (
                entities[0]
                + " and "
                + entities[1]
                + "."
            )

        return (
            ", ".join(entities[:-1])
            + " and "
            + entities[-1]
            + "."
        )

    def repair(
        self,
        extraction,
        verification_results
    ):

        result = {
            "repaired": False,
            "answer": None,
            "reason": None,
            "retained_claims": [],
            "removed_claims": [],
            "retained_ratio": 0.0
        }

        if (
            extraction["abstained"]
            or extraction["requires_review"]
        ):

            result["reason"] = (
                "Abstention requires separate review."
            )

            return result

        if (
            extraction["question_type"]
            != "programming_languages"
        ):

            result["reason"] = (
                "Question type not supported for repair."
            )

            return result

        claims = extraction["claims"]

        if not claims:

            result["reason"] = "No claims available."

            return result

        if any(
            claim["kind"] != "entity_claim"
            or not claim.get("entity")
            for claim in claims
        ):

            result["reason"] = (
                "Answer cannot be safely decomposed."
            )

            return result

        expected_ids = [
            claim["claim_id"]
            for claim in claims
        ]

        actual_ids = [
            item["claim"]["claim_id"]
            for item in verification_results
        ]

        if expected_ids != actual_ids:

            result["reason"] = (
                "Incomplete or inconsistent verification."
            )

            return result

        if any(
            item["status"] == "conflicting_evidence"
            for item in verification_results
        ):

            result["reason"] = (
                "Conflicting evidence requires review."
            )

            return result

        retained = [
            item["claim"]
            for item in verification_results
            if item["status"] == "supported"
        ]

        removed = [
            item["claim"]
            for item in verification_results
            if item["status"] != "supported"
        ]

        ratio = len(retained) / len(claims)

        result["retained_claims"] = retained

        result["removed_claims"] = removed

        result["retained_ratio"] = ratio

        if not removed:

            result["reason"] = (
                "No repair required."
            )

            return result

        if not retained:

            result["reason"] = (
                "No supported claims remain."
            )

            return result

        if ratio < self.min_retained_ratio:

            result["reason"] = (
                "Too few supported claims remain."
            )

            return result

        entities = [
            claim["entity"]
            for claim in retained
        ]

        result["answer"] = self.format_entities(
            entities
        )

        result["repaired"] = True

        result["reason"] = (
            "Unsupported claims removed."
        )

        return result