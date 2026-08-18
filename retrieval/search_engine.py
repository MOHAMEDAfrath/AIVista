import re
from pathlib import Path

from retrieval.preprocessing import preprocess
from retrieval.vsm import VSMRetriever
from retrieval.bm25 import BM25Retriever
from retrieval.language_model import UnigramLanguageModel


class SearchEngine:
    """
    AIVista search engine.

    Loads textual surrogates generated from image metadata
    and BLIP captions, then performs image retrieval using:

    - Vector Space Model (VSM)
    - BM25
    - Unigram Language Model (LM)
    """

    def __init__(self, surrogate_file):

        self.surrogate_file = Path(
            surrogate_file
        )

        self.documents = []

        self.vsm = None
        self.bm25 = None
        self.language_model = None

        # Load image textual surrogates
        self._load_documents()

        # Initialize retrieval models
        self.vsm = VSMRetriever(
            self.documents
        )

        self.bm25 = BM25Retriever(
            self.documents
        )

        self.language_model = UnigramLanguageModel(
            self.documents
        )

    # ---------------------------------------------------------
    # Load textual surrogates
    # ---------------------------------------------------------

    def _load_documents(self):
        """
        Parse textual_surrogates.txt into image documents.

        Each document contains:

        Image
        Source URL
        Alt Text
        BLIP Image Caption
        """

        if not self.surrogate_file.exists():

            raise FileNotFoundError(
                f"Textual surrogate file not found: "
                f"{self.surrogate_file}"
            )

        with open(
            self.surrogate_file,
            "r",
            encoding="utf-8"
        ) as file:

            content = file.read()

        # Each image is separated by a blank line.
        blocks = re.split(
            r"\n\s*\n",
            content.strip()
        )

        for block in blocks:

            lines = block.splitlines()

            image_path = ""
            source_url = ""
            alt_text = ""
            image_caption = ""

            # -------------------------------------------------
            # Read metadata
            # -------------------------------------------------

            for line in lines:

                if line.startswith("Image:"):

                    image_path = line[
                        len("Image:"):
                    ].strip()

                elif line.startswith("Source URL:"):

                    source_url = line[
                        len("Source URL:"):
                    ].strip()

                elif line.startswith("Alt Text:"):

                    alt_text = line[
                        len("Alt Text:"):
                    ].strip()

                elif line.startswith("Image Caption:"):

                    image_caption = line[
                        len("Image Caption:"):
                    ].strip()

            # -------------------------------------------------
            # Combine searchable text
            # -------------------------------------------------

            combined_text = (
                f"{alt_text} "
                f"{image_caption}"
            ).strip()

            tokens = preprocess(
                combined_text
            )

            # -------------------------------------------------
            # Store document
            # -------------------------------------------------

            if image_path:

                self.documents.append(
                    {
                        "image_path": image_path,

                        "source_url": source_url,

                        "alt_text": alt_text,

                        "image_caption": image_caption,

                        # Used by the Flask/Jinja frontend
                        "caption": image_caption,

                        # Text used for retrieval
                        "text": combined_text,

                        "tokens": tokens,
                    }
                )

    # ---------------------------------------------------------
    # Search
    # ---------------------------------------------------------

    def search(
        self,
        query,
        top_k=10,
        model="vsm"
    ):
        """
        Search the image collection.

        Parameters
        ----------
        query : str
            Natural-language image query.

        top_k : int
            Maximum number of results.

        model : str
            Retrieval model:
            vsm
            bm25
            lm

        Returns
        -------
        list
            Ranked image search results.
        """

        # -----------------------------------------------------
        # Preprocess query
        # -----------------------------------------------------

        query_tokens = preprocess(
            query
        )

        if not query_tokens:

            return []

        # -----------------------------------------------------
        # Select retrieval model
        # -----------------------------------------------------

        if model == "vsm":

            results = self.vsm.search(
                query_tokens,
                top_k=top_k
            )

        elif model == "bm25":

            results = self.bm25.search(
                query_tokens,
                top_k=top_k
            )

        elif model == "lm":

            results = self.language_model.search(
                query_tokens,
                top_k=top_k
            )

        else:

            raise ValueError(
                f"Unknown retrieval model: {model}"
            )

        # -----------------------------------------------------
        # Remove zero-score results
        # -----------------------------------------------------
        if model == 'vsm' or model == 'bm25':
            results = [
                result
                for result in results
                if result.get("score", 0) > 0
            ]

        # -----------------------------------------------------
        # Add image metadata
        # -----------------------------------------------------

        document_lookup = {
            document["image_path"]: document
            for document in self.documents
        }

        for result in results:

            image_path = result.get(
                "image_path"
            )

            document = document_lookup.get(
                image_path
            )

            if document:

                result.update(
                    {
                        "source_url": document[
                            "source_url"
                        ],

                        "alt_text": document[
                            "alt_text"
                        ],

                        "image_caption": document[
                            "image_caption"
                        ],

                        # BLIP caption exposed to frontend
                        "caption": document[
                            "image_caption"
                        ],
                    }
                )

        return results

    # ---------------------------------------------------------
    # Get all images
    # ---------------------------------------------------------

    def get_all_images(self):
        """
        Return all indexed images.

        Used by the homepage to display the complete
        image collection with pagination.
        """

        return [
            {
                "image_path": document[
                    "image_path"
                ],

                "source_url": document[
                    "source_url"
                ],

                "alt_text": document[
                    "alt_text"
                ],

                "image_caption": document[
                    "image_caption"
                ],

                # BLIP caption
                "caption": document[
                    "image_caption"
                ],
            }

            for document in self.documents
        ]