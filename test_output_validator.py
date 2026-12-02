
from output_validator import OutputValidator


def main():

    print("=" * 60)
    print("OUTPUT VALIDATOR TESTS")
    print("=" * 60)

    validator = OutputValidator()


    # TEST 1: Valid answer

    result = validator.validate(
        "MSc Computer Science (Data Science).",
        done_reason="stop"
    )

    assert result["valid"] is True
    assert result["abstained"] is False

    print("TEST 1 PASSED - Valid answer")


    # TEST 2: Empty answer

    result = validator.validate("")

    assert result["valid"] is False

    print("TEST 2 PASSED - Empty answer")


    # TEST 3: Whitespace-only answer

    result = validator.validate("    ")

    assert result["valid"] is False

    print("TEST 3 PASSED - Whitespace answer")


    # TEST 4: Repetitive answer

    answer = (
        "Python Java JavaScript SQL " * 10
    )

    result = validator.validate(answer)

    assert result["valid"] is False

    assert result["repetition_ratio"] > 0.25

    print("TEST 4 PASSED - Repetition detection")


    # TEST 5: Truncated answer

    result = validator.validate(
        "The candidate completed an MSc",
        done_reason="length"
    )

    assert result["valid"] is False

    print("TEST 5 PASSED - Truncation detection")


    # TEST 6: Explicit abstention

    result = validator.validate(
        "Not stated.",
        done_reason="stop"
    )

    assert result["valid"] is True

    assert result["abstained"] is True

    print("TEST 6 PASSED - Abstention detection")


    # TEST 7: Excessively long answer

    result = validator.validate(
        "x" * 2001
    )

    assert result["valid"] is False

    print("TEST 7 PASSED - Length validation")


    # TEST 8: Invalid data type

    result = validator.validate(None)

    assert result["valid"] is False

    print("TEST 8 PASSED - Type validation")


    # TEST 9: Short numerical answer

    result = validator.validate(
        "93.12%",
        done_reason="stop"
    )

    assert result["valid"] is True

    assert result["repetition_ratio"] == 0.0

    print("TEST 9 PASSED - Numerical answer")


    # TEST 10: Multiple simultaneous failures

    result = validator.validate(
        "Python Java JavaScript SQL " * 10,
        done_reason="length"
    )

    assert result["valid"] is False

    assert len(result["issues"]) >= 2

    print("TEST 10 PASSED - Multiple failures")


    # TEST 11: Punctuation normalisation

    answer = (
        "Python, Java! JavaScript. SQL? "
        "Python. Java, JavaScript! SQL. "
        "Python: Java? JavaScript, SQL!"
    )

    result = validator.validate(answer)

    assert result["valid"] is False

    print("TEST 11 PASSED - Text normalisation")


    # TEST 12: Structural validity is not truth

    result = validator.validate(
        "The candidate has a PhD in Medicine."
    )

    assert result["valid"] is True

    print("TEST 12 PASSED - Validator scope")


    print("\n" + "=" * 60)
    print("ALL 12 OUTPUT VALIDATOR TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
