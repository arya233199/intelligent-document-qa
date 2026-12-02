
import time
import math

from context_builder import ContextBuilder
from prompt_builder import PromptBuilder
from output_validator import OutputValidator


class RAGPipeline:

    def __init__(
        self,
        retriever,
        llm_client,
        top_k=3,
        similarity_threshold=0.20,
        max_context_chars=4000,
        max_retries=1
    ):

        if top_k <= 0:
            raise ValueError(
                "Top-K must be positive."
            )

        if not -1 <= similarity_threshold <= 1:
            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

        if not isinstance(max_retries, int):
            raise TypeError(
                "Maximum retries must be an integer."
            )

        if max_retries < 0:
            raise ValueError(
                "Maximum retries cannot be negative."
            )

        self.retriever = retriever

        self.llm_client = llm_client

        self.top_k = top_k

        self.similarity_threshold = similarity_threshold

        self.max_retries = max_retries

        self.context_builder = ContextBuilder(
            max_context_chars=max_context_chars
        )

        self.prompt_builder = PromptBuilder()

        self.output_validator = OutputValidator()


    # ======================================
    # PRE-GENERATION ABSTENTION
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
            "generation_attempts": 0,
            "retry_count": 0,
            "validation": None,
            "validation_history": [],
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
    # BUILD CORRECTIVE PROMPT
    # ======================================

    def build_retry_prompt(
        self,
        original_prompt,
        issues
    ):

        feedback = "\n".join(
            f"- {issue}"
            for issue in issues
        )

        return (
            original_prompt
            + "\n\n"
            + "CORRECTION INSTRUCTIONS:\n"
            + "The previous response failed validation.\n"
            + feedback
            + "\n\n"
            + "Answer the original question again. "
            + "Use only the supplied context. "
            + "Be concise and avoid repetition. "
            + "Complete the answer within the output limit. "
            + "If the information is missing, say Not stated."
        )


    # ======================================
    # GENERATION WITH CONTROLLED RETRIES
    # ======================================

    def generate_with_validation(
        self,
        prompt_result
    ):

        original_prompt = prompt_result["user_prompt"]

        current_prompt = original_prompt

        system_prompt = prompt_result["system_prompt"]

        validation_history = []

        total_input_tokens = 0

        total_output_tokens = 0

        total_generation_seconds = 0.0

        total_request_seconds = 0.0

        llm_result = None

        validation = None

        answer = ""

        max_attempts = self.max_retries + 1


        for attempt in range(1, max_attempts + 1):

            print(
                f"\nGeneration attempt "
                f"{attempt}/{max_attempts}"
            )

            llm_result = self.llm_client.generate(
                prompt=current_prompt,
                system_prompt=system_prompt
            )

            answer = llm_result["answer"]

            total_input_tokens += (
                llm_result["input_tokens"]
            )

            total_output_tokens += (
                llm_result["output_tokens"]
            )

            total_request_seconds += (
                llm_result["latency_seconds"]
            )

            total_generation_seconds += (
                llm_result.get(
                    "generation_seconds",
                    0.0
                )
            )

            validation = self.output_validator.validate(
                answer=answer,
                done_reason=llm_result.get(
                    "done_reason"
                )
            )

            validation_history.append({
                "attempt": attempt,
                **validation
            })

            if validation["valid"]:

                print("Output validation passed.")

                break

            print("Output validation failed.")

            for issue in validation["issues"]:

                print("-", issue)

            if attempt < max_attempts:

                print("Retrying with corrective instructions...")

                current_prompt = self.build_retry_prompt(
                    original_prompt,
                    validation["issues"]
                )

            else:

                print("Maximum retry limit reached.")


        tokens_per_second = (
            total_output_tokens
            / total_generation_seconds
            if total_generation_seconds > 0
            else 0.0
        )

        return {
            "answer": answer,
            "validation": validation,
            "validation_history": validation_history,
            "generation_attempts": len(
                validation_history
            ),
            "retry_count": max(
                0,
                len(validation_history) - 1
            ),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "request_seconds": total_request_seconds,
            "tokens_per_second": tokens_per_second,
            "done_reason": llm_result.get(
                "done_reason"
            )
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


        # STEP 3: Validate similarity scores

        for chunk in retrieved_chunks:

            score = float(chunk["similarity"])

            if not math.isfinite(score):

                raise ValueError(
                    "Invalid retrieval similarity score."
                )

        retrieved_chunks = sorted(
            retrieved_chunks,
            key=lambda chunk: float(
                chunk["similarity"]
            ),
            reverse=True
        )

        top_similarity = float(
            retrieved_chunks[0]["similarity"]
        )


        # STEP 4: Pre-generation guardrail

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


        # STEP 7: Generate and validate

        generation_result = (
            self.generate_with_validation(
                prompt_result
            )
        )

        validation = generation_result["validation"]


        # STEP 8: Determine final status

        if not validation["valid"]:

            answer = (
                "Unable to generate a reliable response "
                "after validation. Please rephrase "
                "your question."
            )

            status = "abstained"

            reason = (
                "Output validation failed: "
                + "; ".join(validation["issues"])
            )

        elif validation["abstained"]:

            answer = generation_result["answer"].strip()

            status = "abstained"

            reason = (
                "The model reported insufficient information."
            )

        else:

            answer = generation_result["answer"].strip()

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
            "generation_attempts": (
                generation_result["generation_attempts"]
            ),
            "retry_count": (
                generation_result["retry_count"]
            ),
            "validation": validation,
            "validation_history": (
                generation_result["validation_history"]
            ),
            "performance": {
                "retrieval_seconds": retrieval_time,
                "generation_seconds": (
                    generation_result["request_seconds"]
                ),
                "total_seconds": total_time,
                "input_tokens": (
                    generation_result["input_tokens"]
                ),
                "output_tokens": (
                    generation_result["output_tokens"]
                ),
                "tokens_per_second": (
                    generation_result["tokens_per_second"]
                ),
                "done_reason": (
                    generation_result["done_reason"]
                )
            }
        }
