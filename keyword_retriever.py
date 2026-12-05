
import re
import math

from rank_bm25 import BM25Okapi


class KeywordRetriever:

    TOKEN_PATTERN = re.compile(
        r"c\+\+|c#|\.net|"
        r"\d+(?:\.\d+)?%?|"
        r"[a-z0-9_]+"
    )


    def __init__(
        self,
        chunks,
        k1=1.5,
        b=0.75
    ):

        if not chunks:

            raise ValueError(
                "Document chunks cannot be empty."
            )

        if not math.isfinite(k1) or k1 <= 0:

            raise ValueError(
                "k1 must be positive and finite."
            )

        if not 0 <= b <= 1:

            raise ValueError(
                "b must be between 0 and 1."
            )

        self.k1 = k1

        self.b = b

        self.chunks = []

        self.tokenised_documents = []

        seen_ids = set()

        required_fields = {
            "chunk_id",
            "source",
            "page_number",
            "text"
        }


        # ==================================
        # VALIDATE AND TOKENISE CHUNKS
        # ==================================

        for chunk in chunks:

            if not required_fields.issubset(chunk):

                raise ValueError(
                    "Chunk is missing required fields."
                )

            if chunk["chunk_id"] in seen_ids:

                raise ValueError(
                    "Duplicate chunk ID detected."
                )

            tokens = self.tokenise(
                chunk["text"]
            )

            if not tokens:

                continue

            self.chunks.append(
                dict(chunk)
            )

            self.tokenised_documents.append(
                tokens
            )

            seen_ids.add(
                chunk["chunk_id"]
            )

        if not self.tokenised_documents:

            raise ValueError(
                "No tokenisable documents were found."
            )


        # ==================================
        # BUILD BM25 INDEX
        # ==================================

        self.index = BM25Okapi(
            self.tokenised_documents,
            k1=self.k1,
            b=self.b
        )

        self.document_term_sets = [
            set(tokens)
            for tokens in self.tokenised_documents
        ]


    # ======================================
    # TOKENISATION
    # ======================================

    @classmethod
    def tokenise(cls, text):

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string."
            )

        return cls.TOKEN_PATTERN.findall(
            text.lower()
        )


    # ======================================
    # DOCUMENT COUNT
    # ======================================

    def count(self):

        return len(self.chunks)


    # ======================================
    # KEYWORD RETRIEVAL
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

        query_tokens = self.tokenise(
            question
        )

        if not query_tokens:

            return []

        query_terms = set(
            query_tokens
        )


        # ==================================
        # CALCULATE BM25 SCORES
        # ==================================

        scores = self.index.get_scores(
            query_tokens
        )

        candidates = []


        # ==================================
        # FILTER NON-MATCHING DOCUMENTS
        # ==================================

        for index, document_terms in enumerate(
            self.document_term_sets
        ):

            matched_terms = (
                query_terms & document_terms
            )

            if not matched_terms:

                continue

            score = float(
                scores[index]
            )

            if not math.isfinite(score):

                raise ValueError(
                    "Invalid BM25 score."
                )

            candidates.append({
                "index": index,
                "score": score,
                "matched_terms": sorted(
                    matched_terms
                )
            })


        # ==================================
        # RANK MATCHING DOCUMENTS
        # ==================================

        candidates.sort(
            key=lambda item: (
                -item["score"],
                item["index"]
            )
        )

        results = []


        # ==================================
        # RETURN STRUCTURED RESULTS
        # ==================================

        for rank, candidate in enumerate(
            candidates[:top_k],
            start=1
        ):

            chunk = dict(
                self.chunks[candidate["index"]]
            )

            chunk["bm25_score"] = (
                candidate["score"]
            )

            chunk["keyword_rank"] = rank

            chunk["matched_terms"] = (
                candidate["matched_terms"]
            )

            results.append(chunk)

        return results
