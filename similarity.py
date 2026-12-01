
import math


def cosine_similarity(a, b):

    if len(a) != len(b):
        raise ValueError("Vectors must have equal dimensions.")

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x ** 2 for x in a))

    magnitude_b = math.sqrt(sum(y ** 2 for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero vectors have undefined cosine similarity.")

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity


if __name__ == "__main__":

    a = [1, 2, 3]
    b = [1, 2, 3]
    c = [-1, -2, -3]
    d = [3, 0, -1]

    print("A and B:", round(cosine_similarity(a, b), 4))
    print("A and C:", round(cosine_similarity(a, c), 4))
    print("A and D:", round(cosine_similarity(a, d), 4))
