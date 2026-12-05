import re


class CategoryValidator:

    TAXONOMY = {
        "programming_languages": {
            "python", "java", "javascript",
            "typescript", "sql", "c", "c++",
            "c#", "ruby", "go", "golang",
            "rust", "swift", "kotlin",
            "scala", "r", "php", "perl",
            "matlab", "julia", "dart",
            "haskell", "lua", "fortran",
            "cobol", "bash", "powershell"
        },

        "frameworks": {
            "react", "angular", "vue",
            "fastapi", "django", "flask",
            "spring boot", "spring",
            ".net", "express",
            "pytorch", "tensorflow",
            "langchain", "langgraph"
        },

        "tools": {
            "docker", "kubernetes",
            "git", "github", "jira",
            "selenium", "jenkins",
            "terraform", "postman",
            "power bi", "tableau",
            "excel", "vscode",
            "visual studio code"
        },

        "databases": {
            "postgresql", "mysql",
            "mongodb", "sqlite",
            "redis", "oracle database",
            "sql server", "pgvector",
            "pinecone", "qdrant",
            "weaviate", "chroma"
        },

        "concepts": {
            "rest api", "rest apis",
            "restful api", "restful apis",
            "object-oriented programming",
            "object oriented programming",
            "oop", "data structures",
            "algorithms", "rag", "llm",
            "llms", "generative ai",
            "agentic workflows",
            "prompt engineering",
            "tool calling",
            "function calling",
            "llm guardrails",
            "machine learning",
            "deep learning"
        }
    }

    QUESTION_PATTERNS = {
        "programming_languages": (
            r"\bprogramming languages?\b"
            r"|\bcoding languages?\b"
        ),
        "frameworks": r"\bframeworks?\b",
        "databases": r"\bdatabases?\b",
        "tools": r"\btools?\b"
    }

    def detect_category(self, question):
        question = question.lower()

        matches = [
            category
            for category, pattern
            in self.QUESTION_PATTERNS.items()
            if re.search(pattern, question)
        ]

        if len(matches) == 1:
            return matches[0]

        return None

    def extract_entities(self, text):
        text = text.lower()

        entities = []
        occupied_spans = []

        terms = [
            (term, category)
            for category, values in self.TAXONOMY.items()
            for term in values
        ]

        terms.sort(
            key=lambda item: (
                -len(item[0]),
                item[0],
                item[1]
            )
        )

        for term, category in terms:
            pattern = (
                r"(?<![\w+#])"
                + re.escape(term)
                + r"(?![\w+#])"
            )

            for match in re.finditer(pattern, text):
                start, end = match.span()

                overlaps = any(
                    start < old_end and end > old_start
                    for old_start, old_end in occupied_spans
                )

                if overlaps:
                    continue

                occupied_spans.append((start, end))

                entities.append({
                    "entity": term,
                    "category": category,
                    "start": start,
                    "end": end
                })

        entities.sort(key=lambda item: item["start"])

        return entities

    def validate(self, question, answer, evidence):
        expected_category = self.detect_category(question)

        if expected_category is None:
            return {
                "valid": True,
                "applicable": False,
                "expected_category": None,
                "incorrect_entities": [],
                "unsupported_entities": [],
                "issues": []
            }

        answer_entities = self.extract_entities(answer)
        evidence_entities = self.extract_entities(evidence)

        evidence_names = {
            item["entity"]
            for item in evidence_entities
        }

        incorrect = []
        unsupported = []

        for item in answer_entities:
            if item["category"] != expected_category:
                incorrect.append(item)

            elif item["entity"] not in evidence_names:
                unsupported.append(item)

        issues = [
            f"Category mismatch: {item['entity']} "
            f"belongs to {item['category']}."
            for item in incorrect
        ]

        issues.extend([
            f"Entity not found in evidence: {item['entity']}."
            for item in unsupported
        ])

        return {
            "valid": not issues,
            "applicable": True,
            "expected_category": expected_category,
            "answer_entities": answer_entities,
            "evidence_entities": evidence_entities,
            "incorrect_entities": incorrect,
            "unsupported_entities": unsupported,
            "issues": issues
        }