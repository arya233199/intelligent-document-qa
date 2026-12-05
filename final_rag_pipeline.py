import time

from advanced_rag_pipeline import AdvancedRAGPipeline
from evidence_processor import EvidenceProcessor
from unified_verifier import UnifiedVerifier
from prompt_builder import PromptBuilder


class FinalRAGPipeline(AdvancedRAGPipeline):

    def __init__(
        self,
        retriever,
        llm_client,
        nli_engine,
        entailment_threshold=0.80,
        contradiction_threshold=0.80,
        max_evidence_units=5,
        min_retained_ratio=0.50,
        **kwargs
    ):

        super().__init__(
            retriever=retriever,
            llm_client=llm_client,
            **kwargs
        )

        self.evidence_processor = EvidenceProcessor(
            window_radius=0,
            min_segment_words=3
        )

        self.unified_verifier = UnifiedVerifier(
            nli_engine=nli_engine,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            max_evidence_units=max_evidence_units,
            min_retained_ratio=min_retained_ratio
        )

        self.prompt_builder = PromptBuilder(
            system_prompt=(
                PromptBuilder.ADVANCED_SYSTEM_PROMPT
            )
        )

    def extract_context(self, prompt_result):

        prompt = prompt_result["user_prompt"]

        separator = "\n\nQuestion:\n"

        if separator not in prompt:

            raise ValueError(
                "Unexpected prompt structure."
            )

        context = prompt.rsplit(
            separator,
            1
        )[0]

        if context.startswith("Context:\n"):

            context = context[len("Context:\n"):]

        return context

    def prepare_evidence(self, context):

        import re

        pattern = re.compile(
            r"\[Source \d+\]\n"
            r"Document: ([^\n]+)\n"
            r"Page: (\d+)\n"
            r"Content: (.*?)"
            r"(?=\n\n\[Source \d+\]\n|\Z)",
            re.DOTALL
        )

        chunks = []

        for index, match in enumerate(
            pattern.finditer(context),
            start=1
        ):

            document = match.group(1).strip()

            page = int(match.group(2))

            text = match.group(3).strip()

            if not text:
                continue

            chunks.append({
                "chunk_id": (
                    f"prompt_source_{index}"
                    f"_p{page}_c{index}"
                ),
                "source": document,
                "page_number": page,
                "text": text
            })

        if not chunks:

            raise ValueError(
                "Unable to parse retrieved evidence."
            )

        processed = self.evidence_processor.process(
            selected_chunks=chunks,
            all_chunks=chunks
        )

        # Use original chunks and standalone segments.
        # Avoid reconstructed windows and uncertain
        # heading associations during verification.

        units = [
            unit
            for unit in processed["all_units"]
            if unit["kind"] in {
                "chunk",
                "segment"
            }
        ]

        return {
            "units": units,
            "statistics": processed["statistics"]
        }

    def build_corrective_prompt(
        self,
        original_prompt,
        issues
    ):

        feedback = "\n".join(
            f"- {issue}"
            for issue in issues[:8]
        )

        return (
            original_prompt
            + "\n\nCORRECTION REQUIRED:\n"
            + "The previous answer failed verification.\n"
            + feedback
            + "\n\nAnswer the original question again.\n"
            + "Use only the supplied evidence.\n"
            + "Include only directly relevant facts.\n"
            + "Keep the answer concise.\n"
            + "For programming-language questions, "
            + "use the format: "
            + "The candidate knows Python and Java.\n"
            + "Use only languages supported by the "
            + "actual evidence, not the example.\n"
            + "If information is absent, say Not stated."
        )

    def generate_with_validation(
        self,
        prompt_result
    ):

        original_prompt = prompt_result["user_prompt"]

        system_prompt = prompt_result["system_prompt"]

        question = prompt_result["question"]

        evidence_start = time.perf_counter()

        context = self.extract_context(
            prompt_result
        )

        evidence = self.prepare_evidence(
            context
        )

        evidence_seconds = (
            time.perf_counter() - evidence_start
        )

        evidence_units = evidence["units"]

        current_prompt = original_prompt

        history = []

        total_input_tokens = 0

        total_output_tokens = 0

        total_request_seconds = 0.0

        total_generation_seconds = 0.0

        total_validation_seconds = 0.0

        total_nli_pairs = 0

        answer = ""

        validation = None

        done_reason = None

        max_attempts = self.max_retries + 1

        for attempt in range(
            1,
            max_attempts + 1
        ):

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

            original_answer = response["answer"]

            answer = original_answer

            done_reason = response.get(
                "done_reason"
            )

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

            unified = None

            issues = list(
                structural["issues"]
            )

            accepted = False

            repaired = False

            if structural["valid"]:

                unified = self.unified_verifier.validate(
                    question=question,
                    answer=answer,
                    evidence_units=evidence_units
                )

                total_nli_pairs += unified["nli_pairs"]

                issues.extend(
                    unified["issues"]
                )

                if unified["valid"]:

                    answer = unified["answer"]

                    repaired = (
                        unified["status"] == "repaired"
                    )

                    final_structural = (
                        self.output_validator.validate(
                            answer,
                            "stop"
                        )
                    )

                    accepted = (
                        final_structural["valid"]
                        and not final_structural["abstained"]
                    )

                    if not accepted:

                        issues.extend(
                            final_structural["issues"]
                        )

            total_validation_seconds += (
                time.perf_counter()
                - validation_start
            )

            validation = {
                **structural,
                "valid": accepted,
                "abstained": False,
                "issues": [] if accepted else issues,
                "structural": structural,
                "unified": unified,
                "repaired": repaired and accepted
            }

            history.append({
                "attempt": attempt,
                "answer": original_answer,
                "final_answer": answer,
                "accepted": accepted,
                "validation": validation
            })

            if accepted:

                if repaired:

                    print(
                        "Answer successfully repaired "
                        "and revalidated."
                    )

                else:

                    print(
                        "Answer passed verification."
                    )

                break

            print("Answer failed verification.")

            for issue in issues:

                print(" -", issue)

            if attempt < max_attempts:

                current_prompt = (
                    self.build_corrective_prompt(
                        original_prompt,
                        issues
                    )
                )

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
            "evidence_seconds": evidence_seconds,
            "evidence_statistics": evidence["statistics"],
            "nli_pairs": total_nli_pairs,
            "tokens_per_second": tokens_per_second,
            "done_reason": done_reason
        }

    def answer(self, question):

        result = super().answer(question)

        history = result.get(
            "validation_history",
            []
        )

        unified_history = []

        for attempt in history:

            unified = attempt["validation"].get(
                "unified"
            )

            if unified is not None:

                unified_history.append(unified)

        result["unified_validation_history"] = (
            unified_history
        )

        result["nli_pairs"] = sum(
            item["nli_pairs"]
            for item in unified_history
        )

        result["unified_checks"] = len(
            unified_history
        )

        result["performance"]["validation_seconds"] = sum(
            item["validation_seconds"]
            for item in unified_history
        )

        validation = result.get("validation")

        result["repaired"] = bool(
            validation
            and validation.get("repaired")
            and validation["valid"]
        )

        if result["repaired"]:

            result["status"] = "repaired"

            result["reason"] = (
                "Unsupported claims removed "
                "and retained claims revalidated."
            )

        elif (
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
                "Verification failed after "
                "all generation attempts."
            )

        return result