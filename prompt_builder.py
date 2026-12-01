
class PromptBuilder:

    DEFAULT_SYSTEM_PROMPT = (
        "Read the context and answer the question. "
        "If the answer is missing, say Not stated."
    )

    def __init__(
        self,
        system_prompt=None,
        max_question_chars=500
    ):

        if max_question_chars <= 0:

            raise ValueError(
                "Question limit must be positive."
            )

        if system_prompt is None:

            system_prompt = self.DEFAULT_SYSTEM_PROMPT

        if not isinstance(system_prompt, str):

            raise TypeError(
                "System prompt must be a string."
            )

        if not system_prompt.strip():

            raise ValueError(
                "System prompt cannot be empty."
            )

        self.system_prompt = system_prompt.strip()

        self.max_question_chars = max_question_chars


    # ======================================
    # VALIDATE INPUTS
    # ======================================

    def validate_inputs(self, question, context):

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string."
            )

        if not isinstance(context, str):

            raise TypeError(
                "Context must be a string."
            )

        if not question.strip():

            raise ValueError(
                "Question cannot be empty."
            )

        if not context.strip():

            raise ValueError(
                "Context cannot be empty."
            )

        if len(question.strip()) > self.max_question_chars:

            raise ValueError(
                "Question exceeds the character limit."
            )


    # ======================================
    # BUILD PROMPT
    # ======================================

    def build(self, question, context):

        self.validate_inputs(question, context)

        question = question.strip()

        context = context.strip()

        user_prompt = (
            "Context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}"
        )

        return {
            "system_prompt": self.system_prompt,
            "user_prompt": user_prompt,
            "question": question,
            "context_chars": len(context),
            "prompt_chars": len(user_prompt),
            "total_chars": (
                len(self.system_prompt)
                + len(user_prompt)
            )
        }
