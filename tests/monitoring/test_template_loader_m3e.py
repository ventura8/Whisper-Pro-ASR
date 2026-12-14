"""Pin the stylesheet merge order: the M3 Expressive layer must load last."""

import os
from pathlib import Path

from modules.monitoring import template_loader


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_m3_expressive_layer_is_appended_last(tmp_path: Path) -> None:
    templates = tmp_path / "templates"
    templates.mkdir()
    _write(templates / "page.html", "<html></html>")
    _write(templates / "responsive_shared.css", "/*shared*/")
    _write(templates / "page.css", "/*page*/")
    _write(templates / "m3_expressive.css", "/*m3e*/")

    html, css = template_loader.load_page_html_and_css(str(tmp_path), "page.html", "page.css")

    assert html == "<html></html>"
    assert css.index("/*shared*/") < css.index("/*page*/") < css.index("/*m3e*/")


def test_real_templates_ship_the_m3_expressive_tokens() -> None:
    base = os.path.dirname(template_loader.__file__)
    _, css = template_loader.load_page_html_and_css(base, "dashboard.html", "dashboard.css")
    assert "--md-sys-shape-corner-extra-large" in css
    assert "--md-sys-motion-spring-fast-spatial" in css
    assert css.rstrip().endswith("}")
