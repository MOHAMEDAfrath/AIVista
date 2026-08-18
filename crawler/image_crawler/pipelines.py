import json
import logging
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import scrapy
from scrapy.exceptions import DropItem
from scrapy.pipelines.images import ImagesPipeline


class CustomImagesPipeline(ImagesPipeline):
    """
    Custom Scrapy image pipeline.

    Downloads images and stores metadata required
    for the AIVista annotation and retrieval pipeline.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.metadata = []

    def get_media_requests(self, item, info):
        """
        Generate image download requests.
        """

        for image_url in item["image_urls"]:

            cleaned_url = self.clean_image_url(
                image_url
            )

            try:
                yield scrapy.Request(
                    cleaned_url
                )

            except Exception as exc:
                logging.error(
                    f"Failed to download image: "
                    f"{cleaned_url}. Error: {exc}"
                )

    @staticmethod
    def clean_image_url(img_url):
        """
        Remove query parameters and fragments
        from an image URL.
        """

        parsed_url = urlparse(img_url)

        return urlunparse(
            (
                parsed_url.scheme,
                parsed_url.netloc,
                parsed_url.path,
                "",
                "",
                "",
            )
        )

    def file_path(
        self,
        request,
        response=None,
        info=None,
        *,
        item=None
    ):
        """
        Generate a clean filename for the downloaded image.
        """

        parsed_url = urlparse(request.url)

        filename = Path(
            parsed_url.path
        ).name

        if not filename:
            filename = "image.jpg"

        return filename

    def item_completed(
        self,
        results,
        item,
        info
    ):
        """
        Process an item after its images have been downloaded.
        """

        image_paths = [
            result["path"]
            for ok, result in results
            if ok
        ]

        if not image_paths:
            raise DropItem(
                "Item contains no successfully downloaded images"
            )

        self.metadata.append(
            {
                "image_path": image_paths[0],
                "image_url": item.get(
                    "image_url",
                    item["image_urls"][0]
                ),
                "source_url": item.get(
                    "source_url",
                    ""
                ),
                "alt_text": item.get(
                    "alt_text",
                    ""
                ),
            }
        )

        return item

    def close_spider(self, spider):
        """
        Save collected image metadata when the spider closes.
        """

        project_root = (
            Path(__file__)
            .resolve()
            .parents[2]
        )

        metadata_path = (
            project_root
            / "data"
            / "image_metadata.json"
        )

        metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as metadata_file:

            json.dump(
                self.metadata,
                metadata_file,
                indent=4,
                ensure_ascii=False
            )

        logging.info(
            f"Saved metadata for "
            f"{len(self.metadata)} images to "
            f"{metadata_path}"
        )