import math


def main() -> None:
    """Convert sample next-token log probabilities back to probabilities."""
    # A model might report only its top candidates. These are example values.
    top_candidates = [(" blue", -0.51), (" green", -1.61), (" gray", -2.30)]

    print("Next-token candidates for 'The sky looks'")
    probabilities = []
    for rank, (token, logprob) in enumerate(top_candidates, start=1):
        probability = math.exp(logprob)
        probabilities.append(probability)
        print(f"{rank}. {token!r:10} logprob={logprob:5.2f}  probability={probability:6.1%}")

    print(f"Probability covered by these candidates: {sum(probabilities):.1%}")


if __name__ == "__main__":
    main()
