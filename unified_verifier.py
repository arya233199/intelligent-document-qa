import time

from claim_extractor import ClaimExtractor
from claim_verifier import ClaimVerifier
from answer_repair import AnswerRepair


class UnifiedVerifier:

    def __init__(
        self,
        nli_engine,
        entailment_threshold=0.80,
        contradiction_threshold=0.80,
        max_evidence_units=5,
        min_retained_ratio=0.50
    ):

        self.extractor = ClaimExtractor()

        self.verifier = ClaimVerifier(
            nli_engine=nli_engine,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            max_evidence_units=max_evidence_units
        )

        self.repair_engine = AnswerRepair(
            min_retained_ratio=min_retained_ratio
        )

    def validate(
        self,
        question,
        answer,
        evidence_units
    ):

        start = time.perf_counter()

        extraction = self.extractor.extract(
            question,
            answer
        )

        result = {
            "question": question,
            "original_answer": answer,
            "answer": None,
            "valid": False,
            "status": None,
            "extraction": extraction,
            "claim_results": [],
            "repair": None,
            "issues": [],
            "nli_pairs": 0,
            "supported_claims": 0,
            "total_claims": extraction["claim_count"],
            "validation_seconds": 0.0
        }

        if (
            extraction["abstained"]
            or extraction["requires_review"]
        ):

            result["status"] = (
                "abstention_review_required"
            )

            result["issues"].append(
                "Answerability has not been verified."
            )

            result["validation_seconds"] = (
                time.perf_counter() - start
            )

            return result

        for claim in extraction["claims"]:

            verification = self.verifier.verify(
                question=question,
                claim=claim,
                evidence_units=evidence_units
            )

            result["claim_results"].append(
                verification
            )

            result["nli_pairs"] += (
                verification["nli_pairs"]
            )

            if verification["supported"]:

                result["supported_claims"] += 1

            else:

                result["issues"].append(
                    f"{claim['claim_id']}: "
                    f"{verification['reason']}"
                )

        claim_results = result["claim_results"]

        all_supported = (
            bool(claim_results)
            and all(
                item["supported"]
                for item in claim_results
            )
        )

        if all_supported:

            result["valid"] = True

            result["answer"] = answer

            result["status"] = "validated"

        else:

            repair = self.repair_engine.repair(
                extraction,
                claim_results
            )

            result["repair"] = repair

            if repair["repaired"]:

                # Revalidate the reconstructed answer.
                # Add a recognised sentence prefix so
                # the extractor can decompose it again.

                reconstructed = (
                    "The candidate knows "
                    + repair["answer"]
                )

                repaired_extraction = (
                    self.extractor.extract(
                        question,
                        reconstructed
                    )
                )

                repaired_results = []

                for claim in repaired_extraction["claims"]:

                    verification = self.verifier.verify(
                        question,
                        claim,
                        evidence_units
                    )

                    repaired_results.append(
                        verification
                    )

                    result["nli_pairs"] += (
                        verification["nli_pairs"]
                    )

                repair["revalidation"] = (
                    repaired_results
                )

                repair_valid = (
                    bool(repaired_results)
                    and all(
                        item["supported"]
                        for item in repaired_results
                    )
                )

                if repair_valid:

                    result["valid"] = True

                    result["status"] = "repaired"

                    result["answer"] = repair["answer"]

                else:

                    result["status"] = "rejected"

                    result["issues"].append(
                        "Repaired answer failed verification."
                    )

            else:

                result["status"] = "rejected"

        result["validation_seconds"] = (
            time.perf_counter() - start
        )

        return result