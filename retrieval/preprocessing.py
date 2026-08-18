import re


# Basic English stopword list.
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "with",
}


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    """

    text = text.lower()

    tokens = re.findall(
        r"[^\W\d_]+",
        text,
        flags=re.UNICODE
    )

    return tokens


def preprocess(text: str) -> list[str]:
    """
    Tokenize text and remove basic stopwords.
    """

    tokens = tokenize(text)

    return [
        token
        for token in tokens
        if token not in STOPWORDS
    ]