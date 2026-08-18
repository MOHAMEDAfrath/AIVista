import json
from pathlib import Path

from retrieval.search_engine import SearchEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SURROGATE_FILE = (
    PROJECT_ROOT
    / "data"
    / "textual_surrogates.txt"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "image_metadata.json"
)


class SearchService:

    def __init__(self):

        self.engine = SearchEngine(
            SURROGATE_FILE
        )

        self.metadata = self._load_metadata()


    # ---------------------------------------------------------
    # Load image metadata
    # ---------------------------------------------------------

    def _load_metadata(self):

        if not METADATA_FILE.exists():
            return []

        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)


    # ---------------------------------------------------------
    # Get all images
    # ---------------------------------------------------------

    def get_all_images(self):

        images = []

        for item in self.metadata:

            images.append(
                {
                    "image_path": item.get(
                        "image_path",
                        ""
                    ),

                    "image_url": item.get(
                        "image_url",
                        ""
                    ),

                    "source_url": item.get(
                        "source_url",
                        ""
                    ),

                    "alt_text": item.get(
                        "alt_text",
                        ""
                    ),

                    "caption": item.get(
                        "caption",
                        ""
                    ),

                    "score": 0.0
                }
            )

        return images


    # ---------------------------------------------------------
    # Search
    # ---------------------------------------------------------

    def search(
        self,
        query,
        model="vsm",
        top_k=12
    ):

        return self.engine.search(
            query,
            top_k=top_k,
            model=model
        )