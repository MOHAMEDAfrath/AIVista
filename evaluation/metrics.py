def precision_at_k(
    retrieved,
    relevant,
    k
):
    """
    Calculate Precision@K.

    Parameters
    ----------
    retrieved : list
        Retrieved document/image IDs.

    relevant : set
        Relevant document/image IDs.

    k : int
        Number of results considered.
    """

    retrieved_at_k = retrieved[:k]

    if not retrieved_at_k:
        return 0.0

    relevant_retrieved = sum(
        1
        for document in retrieved_at_k
        if document in relevant
    )

    return relevant_retrieved / len(
        retrieved_at_k
    )


def recall_at_k(
    retrieved,
    relevant,
    k
):
    """
    Calculate Recall@K.
    """

    if not relevant:
        return 0.0

    retrieved_at_k = retrieved[:k]

    relevant_retrieved = sum(
        1
        for document in retrieved_at_k
        if document in relevant
    )

    return relevant_retrieved / len(
        relevant
    )


def f1_at_k(
    retrieved,
    relevant,
    k
):
    """
    Calculate F1@K.
    """

    precision = precision_at_k(
        retrieved,
        relevant,
        k
    )

    recall = recall_at_k(
        retrieved,
        relevant,
        k
    )

    if precision + recall == 0:
        return 0.0

    return (
        2
        * precision
        * recall
        / (precision + recall)
    )


def reciprocal_rank(
    retrieved,
    relevant
):
    """
    Calculate Reciprocal Rank.
    """

    for rank, document in enumerate(
        retrieved,
        start=1
    ):

        if document in relevant:
            return 1 / rank

    return 0.0


def average_precision(
    retrieved,
    relevant
):
    """
    Calculate Average Precision.
    """

    if not relevant:
        return 0.0

    score = 0.0
    relevant_count = 0

    for rank, document in enumerate(
        retrieved,
        start=1
    ):

        if document in relevant:

            relevant_count += 1

            precision = (
                relevant_count / rank
            )

            score += precision

    return score / len(relevant)