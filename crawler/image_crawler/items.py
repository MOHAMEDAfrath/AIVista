import scrapy


class ImageCrawlerItem(scrapy.Item):
    image_urls = scrapy.Field()
    image_path = scrapy.Field()
    image_url = scrapy.Field()
    source_url = scrapy.Field()
    alt_text = scrapy.Field()