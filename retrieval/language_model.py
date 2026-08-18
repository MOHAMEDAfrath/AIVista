import math
from collections import Counter


class UnigramLanguageModel:
    """
    Query Likelihood Language Model using
    Jelinek-Mercer smoothing.
    """

    def __init__(
        self,
        documents,
        lambda_param=0.2
    ):
        """
        Parameters
        ----------
        documents : list of dict
            Documents containing a 'tokens' field.

        lambda_param : float
            Jelinek-Mercer smoothing parameter.
        """

        self.documents = documents

        self.lambda_param = lambda_param

        self.document_term_counts = []

        self.document_lengths = []

        self.collection_term_counts = Counter()

        self.collection_length = 0

        self._build_model()

    # ---------------------------------------------------------
    # Build language model
    # ---------------------------------------------------------

    def _build_model(self):
        """
        Build document and collection statistics.
        """

        for document in self.documents:

            tokens = document["tokens"]

            term_counts = Counter(tokens)

            self.document_term_counts.append(
                term_counts
            )

            document_length = len(tokens)

            self.document_lengths.append(
                document_length
            )

            self.collection_term_counts.update(
                tokens
            )

            self.collection_length += (
                document_length
            )

    # ---------------------------------------------------------
    # Collection probability
    # ---------------------------------------------------------

    def _collection_probability(self, term):
        """
        Calculate P(term | collection).
        """

        term_count = (
            self.collection_term_counts.get(
                term,
                0
            )
        )

        if self.collection_length == 0:
            return 0.0

        return (
            term_count
            / self.collection_length
        )

    # ---------------------------------------------------------
    # Document probability
    # ---------------------------------------------------------

    def _document_probability(
        self,
        term,
        document_index
    ):
        """
        Calculate smoothed P(term | document).
        """

        term_counts = (
            self.document_term_counts[
                document_index
            ]
        )

        document_length = (
            self.document_lengths[
                document_index
            ]
        )

        if document_length == 0:
            return 0.0

        term_count = term_counts.get(
            term,
            0
        )

        document_probability = (
            term_count
            / document_length
        )

        collection_probability = (
            self._collection_probability(
                term
            )
        )

        return (
            (1 - self.lambda_param)
            * document_probability
            +
            self.lambda_param
            * collection_probability
        )

    # ---------------------------------------------------------
    # Score
    # ---------------------------------------------------------

    def _score(
        self,
        query_tokens,
        document_index
    ):
        """
        Calculate the log query likelihood score.
        """

        score = 0.0

        for term in query_tokens:

            probability = (
                self._document_probability(
                    term,
                    document_index
                )
            )

            if probability > 0:

                score += math.log(
                    probability
                )

        return score

    # ---------------------------------------------------------
    # Search
    # ---------------------------------------------------------

    def search(
        self,
        query_tokens,
        top_k=10
    ):
        """
        Rank documents according to
        query likelihood.
        """

        results = []

        for index, document in enumerate(
            self.documents
        ):

            score = self._score(
                query_tokens,
                index
            )

            results.append(
                {
                    "image_path": document[
                        "image_path"
                    ],
                    "score": score,
                }
            )

        results.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        return results[:top_k]