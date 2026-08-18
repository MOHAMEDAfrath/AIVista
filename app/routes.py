from flask import (
    Blueprint,
    render_template,
    request,
    send_from_directory,
    current_app,
)

from app.services.search_service import SearchService


main = Blueprint(
    "main",
    __name__
)


search_service = SearchService()

# Number of images displayed per page
IMAGES_PER_PAGE = 24


# =========================================================
# HOME
# =========================================================

@main.route("/")
def index():

    page = request.args.get(
        "page",
        1,
        type=int
    )

    if page < 1:
        page = 1

    # Get all crawled images
    all_images = search_service.get_all_images()

    total_images = len(all_images)

    total_pages = (
        (total_images + IMAGES_PER_PAGE - 1)
        // IMAGES_PER_PAGE
    )

    if total_pages > 0 and page > total_pages:
        page = total_pages

    start = (
        (page - 1)
        * IMAGES_PER_PAGE
    )

    end = start + IMAGES_PER_PAGE

    images = all_images[start:end]

    return render_template(
        "index.html",
        results=images,
        query="",
        model="vsm",
        page=page,
        total_pages=total_pages,
        total_images=total_images
    )


# =========================================================
# SEARCH
# =========================================================

@main.route("/search")
def search():

    query = request.args.get(
        "q",
        ""
    ).strip()

    model = request.args.get(
        "model",
        "vsm"
    )

    page = request.args.get(
        "page",
        1,
        type=int
    )

    if page < 1:
        page = 1

    results = []

    total_images = 0
    total_pages = 0

    if query:

        # IMPORTANT:
        # Get all matching results first.
        # Do NOT use top_k=12 here.
        all_results = search_service.search(
            query=query,
            model=model,
            top_k=1000
        )

        total_images = len(all_results)

        total_pages = (
            (total_images + IMAGES_PER_PAGE - 1)
            // IMAGES_PER_PAGE
        )

        # If requested page is too large
        if total_pages > 0 and page > total_pages:
            page = total_pages

        # Pagination happens AFTER ranking
        start = (
            (page - 1)
            * IMAGES_PER_PAGE
        )

        end = start + IMAGES_PER_PAGE

        results = all_results[start:end]

    return render_template(
        "index.html",

        results=results,

        query=query,

        model=model,

        page=page,

        total_pages=total_pages,

        total_images=total_images
    )


# =========================================================
# SERVE IMAGES
# =========================================================

@main.route(
    "/images/<path:filename>"
)
def serve_image(filename):

    image_directory = (
        current_app.config[
            "IMAGE_DIRECTORY"
        ]
    )

    return send_from_directory(
        image_directory,
        filename
    )