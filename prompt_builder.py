
class PromptBuilder:

    DEFAULT_SYSTEM_PROMPT = (
        "Read the context and answer the question. "
        "If the answer is missing, say Not stated."
    )

    ADVANCED_SYSTEM_PROMPT = (
        "You are a document question-answering assistant.\n"
        "Answer using only the supplied context.\n"
        "Follow these rules:\n"
        "1. Answer the exact question asked.\n"
        "2. Include only directly relevant information.\n"
        "3. Do not copy entire sections of the document.\n"
        "4. Respect the category requested in the question.\n"
        "5. Do not confuse programming languages with "
        "frameworks, APIs, tools or technical concepts.\n"
        "6. Examine all supplied sources before deciding "
        "that information is missing.\n"
        "7. Recognise equivalent terms and descriptions.\n"
        "8. Do not invent information.\n"
        "9. If the answer is absent from all sources, "
        "respond exactly: Not stated.\n"
        "10. Keep the answer concise."
    )


    def __init__(
        self,
        system_prompt=None,
        max_question_chars=500
    ):

        if max_question_chars <= 0:

            raise ValueError(
                "Maximum question length must be positive."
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
                "Question exceeds maximum length."
            )


    def build(self, question, context):

        self.validate_inputs(
            question,
            context
        )

        question = question.strip()

        context = context.strip()

        user_prompt = (
            "Context:\n"
            + context
            + "\n\nQuestion:\n"
            + question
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
