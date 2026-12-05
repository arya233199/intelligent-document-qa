import re
from decimal import Decimal


class NumericalValidator:

    NUMBER_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(?P<number>"
        r"[-+]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
        r")"
        r"(?P<unit>\s*%|\+)?"
        r"(?![\w])"
    )

    def extract_numbers(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        numbers = []

        for match in self.NUMBER_PATTERN.finditer(text):
            raw_number = match.group("number")
            unit = (match.group("unit") or "").strip()

            value = Decimal(raw_number.replace(",", ""))

            numbers.append({
                "raw": match.group(0),
                "value": str(value.normalize()),
                "unit": unit,
                "start": match.start(),
                "end": match.end()
            })

        return numbers

    def validate(self, answer, evidence):
        answer_numbers = self.extract_numbers(answer)
        evidence_numbers = self.extract_numbers(evidence)

        evidence_values = {
            (item["value"], item["unit"])
            for item in evidence_numbers
        }

        supported = []
        unsupported = []

        for item in answer_numbers:
            key = (item["value"], item["unit"])

            if key in evidence_values:
                supported.append(item)
            else:
                unsupported.append(item)

        return {
            "valid": not unsupported,
            "applicable": bool(answer_numbers),
            "answer_numbers": answer_numbers,
            "evidence_numbers": evidence_numbers,
            "supported_numbers": supported,
            "unsupported_numbers": unsupported,
            "issues": [
                f"Numerical value not found in evidence: {item['raw']}"
                for item in unsupported
            ]
        }