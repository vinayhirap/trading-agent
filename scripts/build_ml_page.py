"""Save web/templates/ml.html, with the shared layout, as a static page. Run after changing either."""
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "static" / "ml" / "index.html"


def render() -> str:
    env = Environment(loader=FileSystemLoader(ROOT / "web" / "templates"), autoescape=True)
    return env.get_template("ml.html").render(active_page="ml", market={"nse_open": False})


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
