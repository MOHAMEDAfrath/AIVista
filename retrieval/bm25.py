import math
from collections import Counter


class BM25Retriever:
    """
    BM25 retrieval model.

    Implements the standard Okapi BM25 scoring function.
    """

    def __init__(
        self,
        documents,
        k1=1.5,
        b=0.75
    ):
        """
        Parameters
        ----------
        documents : list of dict
            Documents containing a 'tokens' field.

        k1 : float
            Controls term-frequency saturation.

        b : float
            Controls document-length normalization.
        """

        self.documents = documents

        self.k1 = k1
        self.b = b

        self.document_frequency = Counter()

        self.document_lengths = []

        self.average_document_length = 0

        self.number_of_documents = len(
            documents
        )

        self._build_index()

    # ---------------------------------------------------------
    # Build index
    # ---------------------------------------------------------

    def _build_index(self):
        """
        Build document frequency statistics
        required by BM25.
        """

        total_length = 0

        for document in self.documents:

            tokens = document["tokens"]

            document_length = len(tokens)

            self.document_lengths.append(
                document_length
            )

            total_length += document_length

            # Count each term once per document.
            unique_terms = set(tokens)

            for term in unique_terms:
                self.document_frequency[term] += 1

        if self.number_of_documents > 0:

            self.average_document_length = (
                total_length
                / self.number_of_documents
            )

    # ---------------------------------------------------------
    # IDF
    # ---------------------------------------------------------

    def _idf(self, term):
        """
        Calculate BM25 inverse document frequency.
        """

        document_frequency = (
            self.document_frequency.get(
                term,
                0
            )
        )

        if document_frequency == 0:
            return 0.0

        return math.log(
            (
                self.number_of_documents
                - document_frequency
                + 0.5
            )
            /
            (
                document_frequency
                + 0.5
            )
            + 1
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
        Calculate BM25 score for one document.
        """

        document = self.documents[
            document_index
        ]

        document_tokens = document[
            "tokens"
        ]

        term_frequency = Counter(
            document_tokens
        )

        document_length = self.document_lengths[
            document_index
        ]

        score = 0.0

        for term in query_tokens:

            if term not in term_frequency:
                continue

            tf = term_frequency[term]

            idf = self._idf(term)

            numerator = (
                tf * (self.k1 + 1)
            )

            denominator = (
                tf
                + self.k1
                * (
                    1
                    - self.b
                    + self.b
                    * (
                        document_length
                        / self.average_document_length
                    )
                )
            )

            score += (
                idf
                * numerator
                / denominator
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
        Search the collection and return
        the highest-scoring documents.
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