
import time
import math

from context_builder import ContextBuilder
from prompt_builder import PromptBuilder


class RAGPipeline:

    def __init__(
        self,
        retriever,
        llm_client,
        top_k=3,
        similarity_threshold=0.20,
        max_context_chars=4000
    ):

        if top_k <= 0:

            raise ValueError(
                "Top-K must be positive."
            )

        if not -1 <= similarity_threshold <= 1:

            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

        self.retriever = retriever

        self.llm_client = llm_client

        self.top_k = top_k

        self.similarity_threshold = similarity_threshold

        self.context_builder = ContextBuilder(
            max_context_chars=max_context_chars
        )

        self.prompt_builder = PromptBuilder()


    # ======================================
    # BUILD ABSTENTION RESPONSE
    # ======================================

    def abstain(
        self,
        question,
        reason,
        top_similarity,
        retrieval_time,
        start_time
    ):

        return {
            "question": question,
            "answer": (
                "Insufficient evidence in the document "
                "to answer this question."
            ),
            "status": "abstained",
            "reason": reason,
            "top_similarity": top_similarity,
            "sources": [],
            "chunks_used": 0,
            "context_chars": 0,
            "llm_called": False,
            "performance": {
                "retrieval_seconds": retrieval_time,
                "generation_seconds": 0.0,
                "total_seconds": (
                    time.perf_counter() - start_time
                ),
                "input_tokens": 0,
                "output_tokens": 0,
                "tokens_per_second": 0.0
            }
        }


    # ======================================
    # MAIN QUESTION ANSWERING METHOD
    # ======================================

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
                "Question exceeds the character limit."
            )


        # STEP 1: Retrieve relevant chunks

        retrieval_start = time.perf_counter()

        retrieved_chunks = self.retriever.retrieve(
            question,
            top_k=self.top_k
        )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )


        # STEP 2: Check empty retrieval

        if not retrieved_chunks:

            return self.abstain(
                question=question,
                reason="No chunks were retrieved.",
                top_similarity=None,
                retrieval_time=retrieval_time,
                start_time=start_time
            )


        # STEP 3: Validate and sort similarity scores

        for chunk in retrieved_chunks:

            score = float(chunk["similarity"])

            if not math.isfinite(score):

                raise ValueError(
                    "Invalid retrieval similarity score."
                )

        retrieved_chunks = sorted(
            retrieved_chunks,
            key=lambda chunk: float(chunk["similarity"]),
            reverse=True
        )

        top_similarity = float(
            retrieved_chunks[0]["similarity"]
        )


        # STEP 4: Apply query-level guardrail

        if top_similarity < self.similarity_threshold:

            return self.abstain(
                question=question,
                reason="Similarity below threshold.",
                top_similarity=top_similarity,
                retrieval_time=retrieval_time,
                start_time=start_time
            )


        # STEP 5: Build context

        context_result = self.context_builder.build(
            retrieved_chunks
        )

        if not context_result["context"]:

            return self.abstain(
                question=question,
                reason="No usable context was available.",
                top_similarity=top_similarity,
                retrieval_time=retrieval_time,
                start_time=start_time
            )


        # STEP 6: Build prompt

        prompt_result = self.prompt_builder.build(
            question=question,
            context=context_result["context"]
        )


        # STEP 7: Generate answer

        llm_result = self.llm_client.generate(
            prompt=prompt_result["user_prompt"],
            system_prompt=prompt_result["system_prompt"]
        )

        answer = llm_result["answer"].strip()

        if not answer:

            raise RuntimeError(
                "LLM returned an empty answer."
            )


        # STEP 8: Detect explicit model abstention

        refusal_phrases = {
            "not stated",
            "the document does not contain this information",
            "the context does not contain this information"
        }

        normalised_answer = answer.lower().rstrip(".!?")

        if normalised_answer in refusal_phrases:

            status = "abstained"

            reason = "The model reported insufficient information."

        else:

            status = "generated"

            reason = None


        # STEP 9: Return structured response

        total_time = time.perf_counter() - start_time

        return {
            "question": question,
            "answer": answer,
            "status": status,
            "reason": reason,
            "top_similarity": top_similarity,
            "sources": context_result["sources"],
            "chunks_used": context_result["chunks_used"],
            "context_chars": context_result["context_chars"],
            "llm_called": True,
            "performance": {
                "retrieval_seconds": retrieval_time,
                "generation_seconds": (
                    llm_result["latency_seconds"]
                ),
                "total_seconds": total_time,
                "input_tokens": llm_result["input_tokens"],
                "output_tokens": llm_result["output_tokens"],
                "tokens_per_second": (
                    llm_result["tokens_per_second"]
                ),
                "done_reason": llm_result.get("done_reason")
            }
        }
