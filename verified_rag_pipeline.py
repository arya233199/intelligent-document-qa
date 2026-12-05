import time

from advanced_rag_pipeline import AdvancedRAGPipeline
from semantic_validator import SemanticValidator
from prompt_builder import PromptBuilder


class VerifiedRAGPipeline(AdvancedRAGPipeline):

    def __init__(
        self,
        retriever,
        llm_client,
        semantic_validator=None,
        entailment_threshold=0.80,
        **kwargs
    ):
        super().__init__(
            retriever=retriever,
            llm_client=llm_client,
            **kwargs
        )

        self.semantic_validator = (
            semantic_validator
            if semantic_validator is not None
            else SemanticValidator(
                entailment_threshold=entailment_threshold
            )
        )

        self.prompt_builder = PromptBuilder(
            system_prompt=(
                PromptBuilder.ADVANCED_SYSTEM_PROMPT
            )
        )

    def build_corrective_prompt(
        self,
        original_prompt,
        issues
    ):
        feedback = "\n".join(
            f"- {issue}" for issue in issues
        )

        return (
            original_prompt
            + "\n\n"
            + "CORRECTION REQUIRED:\n"
            + "The previous answer failed validation.\n"
            + feedback
            + "\n\n"
            + "Answer the original question again.\n"
            + "Use only the supplied context.\n"
            + "Correct the listed problems.\n"
            + "Include only directly relevant information.\n"
            + "Do not discuss the validation feedback.\n"
            + "If the answer is absent, say Not stated."
        )

    def generate_with_validation(self, prompt_result):
        original_prompt = prompt_result["user_prompt"]
        system_prompt = prompt_result["system_prompt"]

        question = prompt_result["question"]

        # Extract the exact context supplied to the LLM.
        context = original_prompt.split(
            "\n\nQuestion:",
            1
        )[0]

        if context.startswith("Context:\n"):
            context = context[len("Context:\n"):]

        current_prompt = original_prompt

        history = []

        total_input_tokens = 0
        total_output_tokens = 0
        total_request_seconds = 0.0
        total_generation_seconds = 0.0
        total_validation_seconds = 0.0

        answer = ""
        done_reason = None
        validation = None

        max_attempts = self.max_retries + 1

        for attempt in range(1, max_attempts + 1):

            print(
                f"\nGeneration attempt "
                f"{attempt}/{max_attempts}"
            )

            request_start = time.perf_counter()

            response = self.llm_client.generate(
                prompt=current_prompt,
                system_prompt=system_prompt
            )

            total_request_seconds += (
                time.perf_counter() - request_start
            )

            answer = response["answer"]
            done_reason = response.get("done_reason")

            total_input_tokens += (
                response.get("input_tokens") or 0
            )

            total_output_tokens += (
                response.get("output_tokens") or 0
            )

            total_generation_seconds += (
                response.get("generation_seconds") or 0
            )

            validation_start = time.perf_counter()

            structural = self.output_validator.validate(
                answer,
                done_reason
            )

            semantic = None
            issues = list(structural["issues"])

            if structural["valid"]:

                semantic = self.semantic_validator.validate(
                    question=question,
                    answer=answer,
                    evidence=context
                )

                issues.extend(semantic["issues"])

            total_validation_seconds += (
                time.perf_counter() - validation_start
            )

            accepted = (
                structural["valid"]
                and semantic is not None
                and semantic["valid"]
            )

            validation = {
                **structural,
                "valid": accepted,
                "abstained": False,
                "issues": issues,
                "structural": structural,
                "semantic": semantic
            }

            history.append({
                "attempt": attempt,
                "answer": answer,
                "accepted": accepted,
                "validation": validation
            })

            if accepted:
                print("Answer passed all validation checks.")
                break

            print("Answer failed validation.")

            for issue in issues:
                print(" -", issue)

            if attempt < max_attempts:

                current_prompt = self.build_corrective_prompt(
                    original_prompt,
                    issues
                )

                print("Preparing corrective retry...")

        tokens_per_second = (
            total_output_tokens
            / total_generation_seconds
            if total_generation_seconds > 0
            else 0.0
        )

        return {
            "answer": answer,
            "validation": validation,
            "validation_history": history,
            "generation_attempts": len(history),
            "retry_count": max(0, len(history) - 1),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "request_seconds": total_request_seconds,
            "validation_seconds": total_validation_seconds,
            "tokens_per_second": tokens_per_second,
            "done_reason": done_reason
        }

    def answer(self, question):
        result = super().answer(question)

        history = result.get(
            "validation_history",
            []
        )

        result["semantic_validation_history"] = [
            item["validation"].get("semantic")
            for item in history
        ]

        validation = result.get("validation")

        result["semantic_validation"] = (
            validation.get("semantic")
            if validation is not None
            else None
        )

        result["semantic_validation_enabled"] = True

        result["semantic_checks"] = sum(
            item is not None
            for item in result[
                "semantic_validation_history"
            ]
        )

        result["nli_calls"] = sum(
            bool(item and item.get("nli_called"))
            for item in result[
                "semantic_validation_history"
            ]
        )

        if (
            result["llm_called"]
            and validation is not None
            and not validation["valid"]
        ):
            result["answer"] = (
                "Unable to verify a reliable answer "
                "from the available evidence."
            )

            result["status"] = "abstained"

            result["reason"] = (
                "Validation failed after all "
                "generation attempts."
            )

        return result