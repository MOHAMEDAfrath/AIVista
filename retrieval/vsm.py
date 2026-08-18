import math
from collections import Counter


class VSMRetriever:
    """
    Vector Space Model retrieval using TF-IDF
    and cosine similarity.
    """

    def __init__(self, documents):
        """
        Parameters
        ----------
        documents : list of dict
            Each document must contain:

            {
                "image_path": "...",
                "text": "..."
            }
        """

        self.documents = documents

        self.document_tokens = []

        self.vocabulary = set()

        self.idf = {}

        self.document_vectors = []

        self._build_index()

    # ---------------------------------------------------------------
    # Index construction
    # ---------------------------------------------------------------

    def _build_index(self):
        """
        Build the TF-IDF index for all documents.
        """

        for document in self.documents:

            tokens = document["tokens"]

            self.document_tokens.append(tokens)

            self.vocabulary.update(tokens)

        self._calculate_idf()

        self._build_document_vectors()

    # ---------------------------------------------------------------
    # IDF
    # ---------------------------------------------------------------

    def _calculate_idf(self):
        """
        Calculate inverse document frequency.

        IDF(t) = log(N / df(t))
        """

        number_of_documents = len(
            self.documents
        )

        document_frequency = Counter()

        for tokens in self.document_tokens:

            unique_terms = set(tokens)

            for term in unique_terms:
                document_frequency[term] += 1

        for term in self.vocabulary:

            df = document_frequency[term]

            self.idf[term] = math.log(
                number_of_documents / df
            )

    # ---------------------------------------------------------------
    # TF
    # ---------------------------------------------------------------

    @staticmethod
    def _calculate_tf(tokens):
        """
        Calculate normalized term frequency.
        """

        term_counts = Counter(tokens)

        total_terms = len(tokens)

        if total_terms == 0:
            return {}

        return {
            term: count / total_terms
            for term, count
            in term_counts.items()
        }

    # ---------------------------------------------------------------
    # TF-IDF
    # ---------------------------------------------------------------

    def _calculate_tfidf(self, tokens):
        """
        Calculate TF-IDF weights for a document.
        """

        tf = self._calculate_tf(tokens)

        return {
            term: tf_value * self.idf.get(term, 0.0)
            for term, tf_value
            in tf.items()
        }

    # ---------------------------------------------------------------
    # Document vectors
    # ---------------------------------------------------------------

    def _build_document_vectors(self):
        """
        Build TF-IDF vectors for every document.
        """

        self.document_vectors = []

        for tokens in self.document_tokens:

            vector = self._calculate_tfidf(
                tokens
            )

            self.document_vectors.append(
                vector
            )

    # ---------------------------------------------------------------
    # Query vector
    # ---------------------------------------------------------------

    def _build_query_vector(self, query_tokens):
        """
        Convert the query into a TF-IDF vector.
        """

        return self._calculate_tfidf(
            query_tokens
        )

    # ---------------------------------------------------------------
    # Cosine similarity
    # ---------------------------------------------------------------

    @staticmethod
    def _cosine_similarity(
        vector_a,
        vector_b
    ):
        """
        Calculate cosine similarity between
        two sparse vectors.
        """

        common_terms = (
            set(vector_a)
            & set(vector_b)
        )

        dot_product = sum(
            vector_a[term]
            * vector_b[term]
            for term in common_terms
        )

        magnitude_a = math.sqrt(
            sum(
                value ** 2
                for value in vector_a.values()
            )
        )

        magnitude_b = math.sqrt(
            sum(
                value ** 2
                for value in vector_b.values()
            )
        )

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return (
            dot_product
            / (magnitude_a * magnitude_b)
        )

    # ---------------------------------------------------------------
    # Search
    # ---------------------------------------------------------------

    def search(
        self,
        query_tokens,
        top_k=10
    ):
        """
        Search the document collection.

        Returns
        -------
        list of dict
            Ranked search results.
        """

        query_vector = (
            self._build_query_vector(
                query_tokens
            )
        )
        
        print("\n========== VSM DEBUG ==========")

        print("Query tokens:")
        print(query_tokens)

        print("\nQuery vector:")
        print(query_vector)

        for index, document in enumerate(self.documents):

            if (
                "watercolor" in document["tokens"]
                or "painting" in document["tokens"]
            ):

                print("\nMatching document:")
                print(document["image_path"])

                print("Tokens:")
                print(document["tokens"])

                print(
                    "watercolor IDF:",
                    self.idf.get("watercolor")
                )

                print(
                    "painting IDF:",
                    self.idf.get("painting")
                )

                print(
                    "Document vector:",
                    self.document_vectors[index]
                )

        print("================================\n")

        results = []

        for index, document in enumerate(
            self.documents
        ):

            score = self._cosine_similarity(
                query_vector,
                self.document_vectors[index]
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