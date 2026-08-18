from pathlib import Path

from flask import Flask


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "images"
)


def create_app():

    app = Flask(__name__)

    app.config["IMAGE_DIRECTORY"] = IMAGE_DIRECTORY

    from app.routes import main

    app.register_blueprint(main)

    return app