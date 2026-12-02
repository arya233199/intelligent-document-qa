
import time
import requests


class LLMClient:

    def __init__(
        self,
        model_name="llama3.2:1b",
        base_url="http://localhost:11434",
        temperature=0.1,
        context_window=2048,
        max_tokens=128,
        timeout=180,
        repeat_penalty=None,
        repeat_last_n=None,
        top_k=None,
        top_p=None
    ):

        self.model_name = model_name

        self.base_url = base_url.rstrip("/")

        self.temperature = temperature

        self.context_window = context_window

        self.max_tokens = max_tokens

        self.timeout = timeout

        self.repeat_penalty = repeat_penalty

        self.repeat_last_n = repeat_last_n

        self.top_k = top_k

        self.top_p = top_p


    # ======================================
    # CHECK OLLAMA CONNECTION
    # ======================================

    def check_connection(self):

        response = requests.get(
            f"{self.base_url}/api/tags",
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        models = [
            model["name"]
            for model in data.get("models", [])
        ]

        if self.model_name not in models:

            raise RuntimeError(
                f"Model {self.model_name} is not installed."
            )

        return True


    # ======================================
    # BUILD GENERATION OPTIONS
    # ======================================

    def build_options(self):

        options = {
            "temperature": self.temperature,
            "num_ctx": self.context_window,
            "num_predict": self.max_tokens
        }

        optional_parameters = {
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "top_k": self.top_k,
            "top_p": self.top_p
        }

        for key, value in optional_parameters.items():

            if value is not None:

                options[key] = value

        return options


    # ======================================
    # GENERATE ANSWER
    # ======================================

    def generate(
        self,
        prompt,
        system_prompt=None
    ):

        if not isinstance(prompt, str):

            raise TypeError(
                "Prompt must be a string."
            )

        if not prompt.strip():

            raise ValueError(
                "Prompt cannot be empty."
            )

        messages = []

        if system_prompt:

            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": self.build_options()
        }

        start = time.perf_counter()

        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()

        latency = time.perf_counter() - start

        answer = data["message"]["content"]

        input_tokens = data.get(
            "prompt_eval_count", 0
        )

        output_tokens = data.get(
            "eval_count", 0
        )

        generation_time = (
            data.get("eval_duration", 0)
            / 1_000_000_000
        )

        load_time = (
            data.get("load_duration", 0)
            / 1_000_000_000
        )

        prompt_time = (
            data.get("prompt_eval_duration", 0)
            / 1_000_000_000
        )

        tokens_per_second = (
            output_tokens / generation_time
            if generation_time > 0
            else 0
        )

        return {
            "answer": answer.strip(),
            "model": self.model_name,
            "latency_seconds": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "generation_seconds": generation_time,
            "model_load_seconds": load_time,
            "prompt_processing_seconds": prompt_time,
            "tokens_per_second": tokens_per_second,
            "done_reason": data.get("done_reason")
        }
