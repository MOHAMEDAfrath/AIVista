# AIVista (AI-Powered Image Retrieval System)

AIVista is an AI-powered image retrieval system that allows users to
search a collection of images using natural-language queries.

The project combines **web image crawling**, **BLIP image captioning**,
**textual surrogate generation**, and classical **Information Retrieval
(IR)** models to rank images based on image descriptions and metadata.

## Features

-   Crawl public-domain/free images from Pixnio
-   Store downloaded images and metadata
-   Generate AI image captions using Salesforce BLIP
-   Combine alt text and BLIP captions into textual surrogates
-   Search using:
    -   Vector Space Model (VSM) with TF-IDF and cosine similarity
    -   BM25
    -   Unigram Language Model
-   Display retrieval scores, AI captions and alt text
-   Browse the complete image collection
-   Pagination for image browsing and search results
-   Flask web interface
-   Retrieval-model evaluation support

## Architecture

``` text
Pixnio
  |
  v
Scrapy Crawler
  |
  +--> data/images/
  +--> image_metadata.json
          |
          v
    BLIP Captioning
          |
          v
  textual_surrogates.txt
          |
          v
    Text Preprocessing
          |
     +----+----+
     |    |    |
    VSM  BM25  LM
     |    |    |
     +----+----+
          |
          v
     Flask Web App
```

## Project Structure

``` text
AIVista/
│
├── annotation/
│   ├── __init__.py
│   └── blip_captioning.py
│
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── search_service.py
│   ├── static/
│   │   └── css/
│   │       └── style.css
│   └── templates/
│       └── index.html
│
├── crawler/
│   └── image_crawler/
│       ├── __init__.py
│       ├── items.py
│       ├── middlewares.py
│       ├── pipelines.py
│       ├── settings.py
│       └── spiders/
│           ├── __init__.py
│           └── image_spider.py
│
├── data/
│   ├── images/
│   ├── image_metadata.json
│   └── textual_surrogates.txt
│
├── evaluation/
│   ├── __init__.py
│   ├── compare_models.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── relevance_judgments.json
│   └── results.json
│
├── retrieval/
│   ├── __init__.py
│   ├── bm25.py
│   ├── indexer.py
│   ├── language_model.py
│   ├── preprocessing.py
│   ├── search_engine.py
│   └── vsm.py
│
├── .gitignore
├── requirements.txt
└── run.py
```

## Technologies

-   Python
-   Flask
-   Scrapy
-   PyTorch
-   Hugging Face Transformers
-   Salesforce BLIP
-   Pillow
-   HTML/CSS/JavaScript
-   TF-IDF
-   Cosine Similarity
-   BM25
-   Unigram Language Model

## Installation

### Clone the repository

``` bash
git clone https://github.com/MOHAMEDAfrath/AIVista.git
cd AIVista
```

### Create a virtual environment

Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

## Image Crawling

The Scrapy crawler collects images and metadata from Pixnio.

Downloaded images are stored in:

``` text
data/images/
```

Metadata is stored in:

``` text
data/image_metadata.json
```

The metadata contains information such as:

-   image filename
-   image URL
-   source URL
-   alt text

The crawler supports Pixnio's paginated image collection.

## BLIP Captioning

AIVista uses:

``` text
Salesforce/blip-image-captioning-base
```

to generate natural-language descriptions for downloaded images.

Run:

``` bash
python annotation/blip_captioning.py
```

The process:

1.  Reads `data/image_metadata.json`
2.  Loads each downloaded image
3.  Generates a BLIP caption
4.  Saves the caption back into the metadata
5.  Creates `data/textual_surrogates.txt`

Example:

``` text
Image: example.jpg
Source URL: https://pixnio.com/tag/free-image
Alt Text: A woman walking her dog near the sea
Image Caption: a woman walking down a path with her dog
```

## Information Retrieval

The searchable representation is created by combining:

``` text
Alt Text + BLIP Image Caption
```

### Preprocessing

`retrieval/preprocessing.py` performs:

-   lowercase conversion
-   word tokenisation
-   stopword removal

### Vector Space Model

`retrieval/vsm.py` implements:

``` text
TF-IDF + Cosine Similarity
```

### BM25

`retrieval/bm25.py` implements BM25 ranking.

### Unigram Language Model

`retrieval/language_model.py` implements the Unigram Language Model.

### Search Engine

`retrieval/search_engine.py` loads the textual surrogates and
coordinates the retrieval models.

Supported models:

``` text
vsm
bm25
lm
```

## Flask Application

Start the application with:

``` bash
python run.py
```

Then open:

``` text
http://127.0.0.1:5000/
```

The interface supports:

-   natural-language image search
-   retrieval model selection
-   retrieval scores
-   AI-generated captions
-   alt text
-   image browsing
-   pagination

Example queries:

``` text
mountain lake
woman with dog
city street
watercolor painting
```

## Pagination

Pagination is implemented for both:

1.  The complete image collection
2.  Search results

This allows the application to handle larger image collections without
rendering every image on one page.

## Evaluation

The `evaluation/` directory contains the retrieval evaluation
components:

``` text
evaluation/
├── compare_models.py
├── evaluate.py
├── metrics.py
├── relevance_judgments.json
└── results.json
```

The evaluation workflow supports comparison of VSM, BM25 and the Unigram
Language Model using relevance judgements and IR metrics.

## Complete Pipeline

``` text
1. Crawl images
        ↓
2. Save image metadata
        ↓
3. Generate BLIP captions
        ↓
4. Create textual surrogates
        ↓
5. Preprocess text
        ↓
6. Build retrieval indexes
        ↓
7. Start Flask application
        ↓
8. Search using VSM / BM25 / LM
        ↓
9. Display ranked images
        ↓
10. Evaluate retrieval performance
```

## Important Files

  -------------------------------------------------------------------------------------
  File                                              Purpose
  ------------------------------------------------- -----------------------------------
  `crawler/image_crawler/spiders/image_spider.py`   Crawls image pages

  `crawler/image_crawler/pipelines.py`              Downloads images and saves metadata

  `annotation/blip_captioning.py`                   Generates BLIP captions

  `data/image_metadata.json`                        Crawled metadata and generated
                                                    captions

  `data/textual_surrogates.txt`                     Searchable textual descriptions

  `retrieval/preprocessing.py`                      Tokenisation and stopword removal

  `retrieval/vsm.py`                                VSM / TF-IDF retrieval

  `retrieval/bm25.py`                               BM25 retrieval

  `retrieval/language_model.py`                     Unigram Language Model

  `retrieval/search_engine.py`                      Retrieval model coordinator

  `app/services/search_service.py`                  Flask/search integration

  `app/routes.py`                                   Web routes and pagination

  `app/templates/index.html`                        User interface

  `evaluation/evaluate.py`                          Retrieval evaluation

  `evaluation/compare_models.py`                    Model comparison

  `run.py`                                          Application entry point
  -------------------------------------------------------------------------------------


## Future Improvements

-   Semantic image embeddings using CLIP
-   Hybrid lexical and semantic retrieval
-   Query expansion
-   Stemming or lemmatisation
-   Relevance feedback
-   Image deduplication
-   Batch BLIP caption generation
-   Improved crawler retry and rate-limit handling
-   Larger-scale evaluation
-   Retrieval-result visualisation

## Author

**Mohamed Afrath Segu Mohamed**
