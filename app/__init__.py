
from pathlib import Path
from flask import Flask


def create_app():

    project_root = Path(__file__).resolve().parents[1]

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder=str(project_root / "static"),
        static_url_path="/static"
    )

    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

    from app.routes import main
    app.register_blueprint(main)

    return app
