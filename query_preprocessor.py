
from keyword_retriever import KeywordRetriever


class QueryPreprocessor:

    STOP_WORDS = {
        "a", "an", "the",
        "is", "are", "was", "were",
        "what", "which", "where",
        "when", "who", "how",
        "did", "does", "do",
        "of", "to", "in", "on",
        "for", "and", "at", "by",
        "with", "from",
        "has", "have", "had",
        "be", "been", "being"
    }

    def __init__(
        self,
        remove_stop_words=True
    ):

        self.remove_stop_words = remove_stop_words


    def process(self, query):

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        if not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        original_tokens = (
            KeywordRetriever.tokenise(query)
        )

        if self.remove_stop_words:

            processed_tokens = [
                token
                for token in original_tokens
                if token not in self.STOP_WORDS
            ]

        else:

            processed_tokens = original_tokens.copy()

        processed_query = " ".join(
            processed_tokens
        )

        return {
            "original_query": query,
            "original_tokens": original_tokens,
            "processed_tokens": processed_tokens,
            "processed_query": processed_query,
            "removed_tokens": (
                len(original_tokens)
                - len(processed_tokens)
            )
        }


def main():

    preprocessor = QueryPreprocessor()

    queries = [
        "Which medical school did the candidate attend?",
        "What is the candidate's highest educational qualification?",
        "What accuracy did the multimodal satellite model achieve?",
        "Python Java JavaScript SQL",
        "C++ C# .NET 93.12%",
        "the is a an",
        "Which skills are not listed?"
    ]

    print("=" * 60)
    print("QUERY PREPROCESSING DEMO")
    print("=" * 60)

    for query in queries:

        result = preprocessor.process(query)

        print("\nOriginal query:")
        print(result["original_query"])

        print("\nProcessed query:")
        print(result["processed_query"])

        print(
            "Removed tokens:",
            result["removed_tokens"]
        )

        print("-" * 60)

    # Basic automated tests

    assert preprocessor.process(
        "the Python and SQL"
    )["processed_query"] == "python sql"

    assert preprocessor.process(
        "C++ C# .NET 93.12%"
    )["processed_query"] == "c++ c# .net 93.12%"

    assert preprocessor.process(
        "the is a an"
    )["processed_query"] == ""

    assert "not" in preprocessor.process(
        "Which skills are not listed?"
    )["processed_tokens"]

    print("\nALL 4 PREPROCESSING TESTS PASSED!")


if __name__ == "__main__":

    main()
