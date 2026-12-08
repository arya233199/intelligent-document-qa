import re

from evidence_cleaner import EvidenceCleaner


class CitationBuilder:

    def __init__(self):

        self.cleaner = EvidenceCleaner()

    def extract_supporting_evidence(self, result):

        history = result.get(
            "unified_validation_history",
            []
        )

        if not history:
            return []

        validation = history[-1]

        if not validation.get("valid"):
            return []

        if validation.get("status") == "repaired":

            claim_results = (
                validation.get("repair") or {}
            ).get("revalidation", [])

        else:

            claim_results = validation.get(
                "claim_results",
                []
            )

        evidence = []

        for claim_result in claim_results:

            if not claim_result.get("supported"):
                continue

            for unit in claim_result.get("evidence", []):

                if unit.get("text"):

                    evidence.append({
                        "claim": claim_result["claim"]["text"],
                        "text": unit["text"],
                        "method": claim_result["method"]
                    })

        return evidence

    def build(self, result):

        if result.get("status") in {
            "abstained",
            "blocked"
        }:

            return []

        evidence = self.extract_supporting_evidence(
            result
        )

        citations = []

        seen = set()

        for source in result.get("sources", []):

            source_text = self.cleaner.flatten(
                source.get("text", "")
            )

            if not source_text:
                continue

            matches = []

            for unit in evidence:

                evidence_text = self.cleaner.flatten(
                    unit["text"]
                )

                if (
                    evidence_text
                    and evidence_text in source_text
                ):

                    matches.append(unit)

            if not matches:
                continue

            key = (
                source["document"],
                source["page_number"],
                source["chunk_id"]
            )

            if key in seen:
                continue

            seen.add(key)

            citations.append({
                "citation_id": len(citations) + 1,
                "document": source["document"],
                "page_number": source["page_number"],
                "chunk_id": source["chunk_id"],
                "supporting_evidence": matches
            })

        return citations

    def format(self, citations):

        return "\n".join(
            f"[{citation['citation_id']}] "
            f"{citation['document']} "
            f"- Page {citation['page_number']}"
            for citation in citations
        )