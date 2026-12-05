
import math

from query_preprocessor import QueryPreprocessor


class HybridRetriever:

    def __init__(
        self,
        semantic_retriever,
        keyword_retriever,
        candidate_k=5,
        rrf_k=60,
        semantic_weight=0.5,
        remove_stop_words=True
    ):

        if not isinstance(candidate_k, int):
            raise TypeError(
                "Candidate-K must be an integer."
            )

        if candidate_k <= 0:
            raise ValueError(
                "Candidate-K must be positive."
            )

        if not math.isfinite(rrf_k) or rrf_k <= 0:
            raise ValueError(
                "RRF-K must be positive and finite."
            )

        if not 0 <= semantic_weight <= 1:
            raise ValueError(
                "Semantic weight must be between 0 and 1."
            )

        self.semantic_retriever = semantic_retriever

        self.keyword_retriever = keyword_retriever

        self.candidate_k = candidate_k

        self.rrf_k = rrf_k

        self.semantic_weight = semantic_weight

        self.keyword_weight = 1 - semantic_weight

        self.preprocessor = QueryPreprocessor(
            remove_stop_words=remove_stop_words
        )


    # ======================================
    # RECIPROCAL RANK FUSION
    # ======================================

    def fuse_results(
        self,
        semantic_results,
        keyword_results,
        top_k=3
    ):

        if not isinstance(top_k, int):
            raise TypeError(
                "Top-K must be an integer."
            )

        if top_k <= 0:
            raise ValueError(
                "Top-K must be positive."
            )

        fused = {}

        required_fields = {
            "chunk_id",
            "source",
            "page_number",
            "text"
        }

        rankings = [
            (
                "semantic",
                semantic_results,
                self.semantic_weight
            ),
            (
                "keyword",
                keyword_results,
                self.keyword_weight
            )
        ]


        for method, results, weight in rankings:

            if weight == 0:
                continue

            seen_ids = set()

            for rank, result in enumerate(
                results,
                start=1
            ):

                if not required_fields.issubset(result):
                    raise ValueError(
                        "Missing required chunk metadata."
                    )

                chunk_id = result["chunk_id"]

                if chunk_id in seen_ids:
                    continue

                seen_ids.add(chunk_id)

                contribution = (
                    weight / (self.rrf_k + rank)
                )


                # Create a unique fused record

                if chunk_id not in fused:

                    fused[chunk_id] = {
                        "chunk_id": chunk_id,
                        "source": result["source"],
                        "page_number": result["page_number"],
                        "text": result["text"],
                        "similarity": None,
                        "bm25_score": None,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "semantic_contribution": 0.0,
                        "keyword_contribution": 0.0,
                        "rrf_score": 0.0,
                        "matched_terms": []
                    }

                record = fused[chunk_id]

                record["rrf_score"] += contribution


                # Preserve original semantic scores

                if method == "semantic":

                    similarity = float(
                        result["similarity"]
                    )

                    if not math.isfinite(similarity):
                        raise ValueError(
                            "Invalid similarity score."
                        )

                    record["similarity"] = similarity

                    record["semantic_rank"] = rank

                    record["semantic_contribution"] = (
                        contribution
                    )


                # Preserve original keyword scores

                else:

                    bm25_score = float(
                        result["bm25_score"]
                    )

                    if not math.isfinite(bm25_score):
                        raise ValueError(
                            "Invalid BM25 score."
                        )

                    record["bm25_score"] = bm25_score

                    record["keyword_rank"] = rank

                    record["keyword_contribution"] = (
                        contribution
                    )

                    record["matched_terms"] = list(
                        result.get("matched_terms", [])
                    )


        # ==================================
        # SORT BY FUSED SCORE
        # ==================================

        ranked_results = sorted(
            fused.values(),
            key=lambda result: (
                -result["rrf_score"],
                result["chunk_id"]
            )
        )

        final_results = ranked_results[:top_k]

        for rank, result in enumerate(
            final_results,
            start=1
        ):

            result["hybrid_rank"] = rank

        return final_results


    # ======================================
    # HYBRID RETRIEVAL
    # ======================================

    def retrieve(
        self,
        question,
        top_k=3
    ):

        if not isinstance(question, str):
            raise TypeError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        if not isinstance(top_k, int):
            raise TypeError(
                "Top-K must be an integer."
            )

        if top_k <= 0:
            raise ValueError(
                "Top-K must be positive."
            )

        search_k = max(
            self.candidate_k,
            top_k
        )

        semantic_results = []

        keyword_results = []


        # ==================================
        # SEMANTIC SEARCH
        # ==================================

        if self.semantic_weight > 0:

            semantic_results = (
                self.semantic_retriever.retrieve(
                    question,
                    top_k=search_k
                )
            )


        # ==================================
        # KEYWORD SEARCH
        # ==================================

        if self.keyword_weight > 0:

            processed = self.preprocessor.process(
                question
            )

            keyword_query = processed[
                "processed_query"
            ]

            if keyword_query:

                keyword_results = (
                    self.keyword_retriever.retrieve(
                        keyword_query,
                        top_k=search_k
                    )
                )


        # ==================================
        # FUSE BOTH RANKINGS
        # ==================================

        return self.fuse_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            top_k=top_k
        )
