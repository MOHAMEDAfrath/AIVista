import scrapy
from urllib.parse import urlparse


class ImageSpider(scrapy.Spider):

    name = "image_spider"

    allowed_domains = [
        "pixnio.com"
    ]

    start_urls = [
        "https://pixnio.com/tag/free-image"
    ]

    max_images = 1000

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.image_count = 0
        self.page_number = 1
        self.seen_images = set()

    def parse(self, response):

        self.logger.info(
            f"========== PAGE {self.page_number} =========="
        )

        self.logger.info(
            f"URL: {response.url}"
        )

        # -------------------------------------------------
        # Extract images
        # -------------------------------------------------

        for image in response.css("img"):

            if self.image_count >= self.max_images:
                self.logger.info(
                    "Reached 1000 images."
                )
                return

            # -------------------------------------------------
            # Lazy-loaded image URL
            # -------------------------------------------------

            image_url = (
                image.attrib.get("data-src")
                or image.attrib.get("data-lazy-src")
                or image.attrib.get("data-original")
                or image.attrib.get("src")
            )

            if not image_url:
                continue

            image_url = response.urljoin(
                image_url
            )

            # -------------------------------------------------
            # Remove duplicates
            # -------------------------------------------------

            if image_url in self.seen_images:
                continue

            self.seen_images.add(
                image_url
            )

            # -------------------------------------------------
            # Only accept actual image files
            # -------------------------------------------------

            path = urlparse(
                image_url
            ).path.lower()

            if not path.endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp"
                )
            ):
                continue

            alt_text = image.attrib.get(
                "alt",
                ""
            ).strip()

            self.image_count += 1

            self.logger.info(
                f"IMAGE "
                f"{self.image_count}/"
                f"{self.max_images}: "
                f"{image_url}"
            )

            yield {
                "image_urls": [
                    image_url
                ],

                "image_path": (
                    image_url
                    .split("/")[-1]
                ),

                "source_url": response.url,

                "alt_text": alt_text,
            }

        # -------------------------------------------------
        # Stop when we reach 1000
        # -------------------------------------------------

        if self.image_count >= self.max_images:

            self.logger.info(
                "======================================"
            )

            self.logger.info(
                "Reached 1000 images."
            )

            self.logger.info(
                f"Total images: {self.image_count}"
            )

            self.logger.info(
                "Crawler finished."
            )

            return

        # -------------------------------------------------
        # Build next page URL
        # -------------------------------------------------

        self.page_number += 1

        next_url = (
            f"https://pixnio.com/"
            f"tag/free-image/"
            f"page/{self.page_number}"
        )

        self.logger.info(
            f"NEXT PAGE: {next_url}"
        )

        yield scrapy.Request(
            next_url,
            callback=self.parse,
            errback=self.handle_error,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 "
                    "(KHTML, like Gecko) "
                    "Chrome/150.0.0.0 Safari/537.36"
                ),
                 "Accept": (
                    "text/html,application/xhtml+xml,"
                    "application/xml;q=0.9,image/avif,"
                    "image/webp,*/*;q=0.8"
                ),
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": response.url,
            }
        )
        
    def handle_error(self, failure):

        request = failure.request

        self.logger.error(
            "======================================"
        )

        self.logger.error(
            f"FAILED URL: {request.url}"
        )

        if failure.value.response:

            response = failure.value.response

            self.logger.error(
                f"STATUS CODE: {response.status}"
            )

            self.logger.error(
                f"HEADERS: {response.headers}"
            )

        self.logger.error(
            f"ERROR: {failure.value}"
        )

        self.logger.error(
            "======================================"
        )