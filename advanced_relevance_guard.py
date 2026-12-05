
import math

from relevance_guard import RelevanceGuard
from query_preprocessor import QueryPreprocessor
from keyword_retriever import KeywordRetriever


class AdvancedRelevanceGuard:

    def __init__(
        self,
        reranker_threshold=-10.564126,
        semantic_threshold=0.20,
        use_secondary_guard=True
    ):

        if not -1 <= semantic_threshold <= 1:
            raise ValueError(
                "Invalid semantic threshold."
            )

        self.reranker_threshold = reranker_threshold

        self.semantic_threshold = semantic_threshold

        self.use_secondary_guard = use_secondary_guard

        self.primary_guard = RelevanceGuard(
            threshold=reranker_threshold,
            score_field="reranker_score"
        )

        self.preprocessor = QueryPreprocessor(
            remove_stop_words=True
        )


    def evaluate(self, question, chunks):

        primary = self.primary_guard.evaluate(
            chunks
        )

        semantic_scores = []

        for chunk in chunks:

            score = chunk.get("similarity")

            if score is not None:

                score = float(score)

                if not math.isfinite(score):
                    raise ValueError(
                        "Invalid semantic score."
                    )

                semantic_scores.append(score)

        top_similarity = (
            max(semantic_scores)
            if semantic_scores
            else None
        )

        processed = self.preprocessor.process(
            question
        )

        query_terms = set(
            processed["processed_tokens"]
        )

        evidence_terms = set()

        for chunk in chunks:

            evidence_terms.update(
                KeywordRetriever.tokenise(
                    chunk["text"]
                )
            )

        matched_terms = sorted(
            query_terms & evidence_terms
        )

        keyword_coverage = (
            len(matched_terms) / len(query_terms)
            if query_terms
            else 0.0
        )

        result = {
            "accepted": primary["accepted"],
            "reason": primary["reason"],
            "top_reranker_score": primary["top_score"],
            "top_similarity": top_similarity,
            "reranker_threshold": self.reranker_threshold,
            "semantic_threshold": self.semantic_threshold,
            "matched_terms": matched_terms,
            "keyword_coverage": keyword_coverage,
            "secondary_guard_triggered": False,
            "chunks": primary["chunks"]
        }

        if not primary["accepted"]:

            return result

        weak_semantic = (
            top_similarity is None
            or top_similarity < self.semantic_threshold
        )

        weak_reranker = (
            primary["top_score"] < 0
        )

        no_keyword_evidence = (
            len(matched_terms) == 0
        )

        if (
            self.use_secondary_guard
            and weak_semantic
            and weak_reranker
            and no_keyword_evidence
        ):

            result["accepted"] = False

            result["reason"] = (
                "Insufficient evidence across "
                "semantic, keyword and reranker signals."
            )

            result["secondary_guard_triggered"] = True

            result["chunks"] = []

        return result
