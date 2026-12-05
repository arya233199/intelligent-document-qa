
import time

from rag_pipeline import RAGPipeline
from advanced_relevance_guard import AdvancedRelevanceGuard


class AdvancedRAGPipeline(RAGPipeline):

    def __init__(
        self,
        retriever,
        llm_client,
        top_k=3,
        reranker_threshold=-10.564126,
        semantic_threshold=0.20,
        max_context_chars=4000,
        max_retries=1,
        use_secondary_guard=True
    ):

        super().__init__(
            retriever=retriever,
            llm_client=llm_client,
            top_k=top_k,
            similarity_threshold=semantic_threshold,
            max_context_chars=max_context_chars,
            max_retries=max_retries
        )

        self.relevance_guard = AdvancedRelevanceGuard(
            reranker_threshold=reranker_threshold,
            semantic_threshold=semantic_threshold,
            use_secondary_guard=use_secondary_guard
        )


    def answer(self, question):

        start_time = time.perf_counter()

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        if len(question) > self.prompt_builder.max_question_chars:

            raise ValueError(
                "Question exceeds maximum length."
            )

        # STAGE 1: Advanced retrieval

        retrieval_start = time.perf_counter()

        chunks = self.retriever.retrieve(
            question,
            top_k=self.top_k
        )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )

        retrieval_performance = dict(
            getattr(
                self.retriever,
                "last_performance",
                {}
            )
        )

        # STAGE 2: Relevance guardrail

        guard_start = time.perf_counter()

        guard_result = self.relevance_guard.evaluate(
            question,
            chunks
        )

        guard_time = (
            time.perf_counter() - guard_start
        )

        diagnostics = {
            key: value
            for key, value in guard_result.items()
            if key != "chunks"
        }

        top_similarity = guard_result[
            "top_similarity"
        ]

        top_reranker_score = guard_result[
            "top_reranker_score"
        ]

        def attach_diagnostics(result):

            result["relevance"] = diagnostics

            result["top_reranker_score"] = (
                top_reranker_score
            )

            result["retrieval_performance"] = (
                retrieval_performance
            )

            result["performance"][
                "guard_seconds"
            ] = guard_time

            return result

        if not guard_result["accepted"]:

            result = self.abstain(
                question,
                guard_result["reason"],
                top_similarity,
                retrieval_time,
                start_time
            )

            return attach_diagnostics(result)

        # STAGE 3: Preserve reranked ordering

        accepted_chunks = guard_result["chunks"]

        context_result = self.context_builder.build(
            accepted_chunks
        )

        if not context_result["context"]:

            result = self.abstain(
                question,
                "No usable context available.",
                top_similarity,
                retrieval_time,
                start_time
            )

            return attach_diagnostics(result)

        # Preserve advanced retrieval metadata

        chunk_lookup = {
            chunk["chunk_id"]: chunk
            for chunk in accepted_chunks
        }

        sources = context_result["sources"]

        for source in sources:

            original = chunk_lookup[
                source["chunk_id"]
            ]

            for field in [
                "similarity",
                "bm25_score",
                "rrf_score",
                "semantic_rank",
                "keyword_rank",
                "reranker_score",
                "reranker_rank",
                "original_rank",
                "matched_terms"
            ]:

                source[field] = original.get(field)

        # STAGE 4: Prompt construction

        prompt_result = self.prompt_builder.build(
            question,
            context_result["context"]
        )

        # STAGE 5: Generation and validation

        generation = self.generate_with_validation(
            prompt_result
        )

        validation = generation["validation"]

        answer = generation["answer"]

        status = "generated"

        reason = None

        if not validation["valid"]:

            status = "abstained"

            reason = (
                "Output validation failed "
                "after generation attempts."
            )

            answer = (
                "Unable to generate a reliable "
                "response. Please rephrase "
                "your question."
            )

        elif validation["abstained"]:

            status = "abstained"

            reason = (
                "The model reported "
                "insufficient evidence."
            )

        # STAGE 6: Build structured response

        result = {
            "question": question,
            "answer": answer,
            "status": status,
            "reason": reason,
            "top_similarity": top_similarity,
            "sources": sources,
            "chunks_used": context_result[
                "chunks_used"
            ],
            "context_chars": context_result[
                "context_chars"
            ],
            "llm_called": True,
            "generation_attempts": generation[
                "generation_attempts"
            ],
            "retry_count": generation[
                "retry_count"
            ],
            "validation": validation,
            "validation_history": generation[
                "validation_history"
            ],
            "performance": {
                "retrieval_seconds": retrieval_time,
                "generation_seconds": generation[
                    "request_seconds"
                ],
                "total_seconds": (
                    time.perf_counter() - start_time
                ),
                "input_tokens": generation[
                    "input_tokens"
                ],
                "output_tokens": generation[
                    "output_tokens"
                ],
                "tokens_per_second": generation[
                    "tokens_per_second"
                ],
                "done_reason": generation[
                    "done_reason"
                ]
            }
        }

        return attach_diagnostics(result)
