import math
import time

from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=4,
        max_length=512,
        device="cpu",
        model=None
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        if max_length <= 0:
            raise ValueError(
                "Maximum length must be positive."
            )

        self.model_name = model_name

        self.batch_size = batch_size

        self.max_length = max_length

        self.device = device

        start = time.perf_counter()

        if model is None:

            print("Loading cross-encoder model...")

            self.model = CrossEncoder(
                model_name,
                device=device,
                max_length=max_length
            )

        else:

            self.model = model

        self.load_time = (
            time.perf_counter() - start
        )


    def rerank(
        self,
        question,
        chunks,
        top_k=3
    ):

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string."
            )

        if not question.strip():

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

        if not chunks:

            return []

        question = question.strip()

        pairs = []

        unique_chunks = []

        seen_ids = set()

        required_fields = {
            "chunk_id",
            "source",
            "page_number",
            "text"
        }

        for chunk in chunks:

            if not required_fields.issubset(chunk):

                raise ValueError(
                    "Missing required chunk metadata."
                )

            chunk_id = chunk["chunk_id"]

            if chunk_id in seen_ids:

                continue

            text = chunk["text"].strip()

            if not text:

                continue

            seen_ids.add(chunk_id)

            unique_chunks.append(chunk)

            pairs.append(
                (question, text)
            )

        if not pairs:

            return []

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        if len(scores) != len(unique_chunks):

            raise RuntimeError(
                "Score and candidate count mismatch."
            )

        results = []

        for original_rank, (chunk, score) in enumerate(
            zip(unique_chunks, scores),
            start=1
        ):

            score = float(score)

            if not math.isfinite(score):

                raise ValueError(
                    "Invalid reranking score."
                )

            result = dict(chunk)

            result["original_rank"] = original_rank

            result["reranker_score"] = score

            results.append(result)

        results.sort(
            key=lambda result: (
                -result["reranker_score"],
                result["original_rank"]
            )
        )

        results = results[:top_k]

        for rank, result in enumerate(
            results,
            start=1
        ):

            result["reranker_rank"] = rank

        return results


class RerankedRetriever:

    def __init__(
        self,
        retriever,
        reranker,
        candidate_k=10
    ):

        if candidate_k <= 0:

            raise ValueError(
                "Candidate-K must be positive."
            )

        self.retriever = retriever

        self.reranker = reranker

        self.candidate_k = candidate_k

        self.last_performance = {}


    def retrieve(
        self,
        question,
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

        start = time.perf_counter()

        candidates = self.retriever.retrieve(
            question,
            top_k=max(
                self.candidate_k,
                top_k
            )
        )

        retrieval_time = (
            time.perf_counter() - start
        )

        reranking_start = time.perf_counter()

        results = self.reranker.rerank(
            question,
            candidates,
            top_k=top_k
        )

        reranking_time = (
            time.perf_counter() - reranking_start
        )

        self.last_performance = {
            "retrieval_seconds": retrieval_time,
            "reranking_seconds": reranking_time,
            "total_seconds": (
                time.perf_counter() - start
            ),
            "candidates_received": len(candidates),
            "results_returned": len(results)
        }

        return results