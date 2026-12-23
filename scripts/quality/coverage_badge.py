#!/usr/bin/env python3
"""Draw assets/coverage.svg from a Cobertura coverage.xml.

In-house and standard library only: genbadge did this, but it was the one thing that pulled
Pillow into the test image, for formats this project never drew, so an unfixed Pillow
advisory failed the dependency audit over a badge.

Usage: python3 scripts/quality/coverage_badge.py <coverage.xml> <output.svg>
"""

import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_ROOT_TAG = re.compile(r"<coverage\b[^>]*>")
_ATTRIBUTE = re.compile(r'([\w-]+)="([^"]*)"')
#: (minimum percentage, colour), best first; the last entry catches everything.
_COLOURS = ((90.0, "#4b0"), (75.0, "#a4a61d"), (60.0, "#fe7d37"), (0.0, "#e05d44"))

_BADGE = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="114" height="20" role="img" aria-label="coverage: {text}">'
    "<title>coverage: {text}</title>"
    '<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
    '<stop offset="1" stop-opacity=".1"/></linearGradient>'
    '<clipPath id="r"><rect width="114" height="20" rx="3"/></clipPath>'
    '<g clip-path="url(#r)"><rect width="61" height="20" fill="#555"/>'
    '<rect x="61" width="53" height="20" fill="{colour}"/><rect width="114" height="20" fill="url(#s)"/></g>'
    '<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">'
    '<text x="31.5" y="15" fill="#010101" fill-opacity=".3" aria-hidden="true">coverage</text><text x="31.5" y="14">coverage</text>'
    '<text x="86.5" y="15" fill="#010101" fill-opacity=".3" aria-hidden="true">{text}</text><text x="86.5" y="14">{text}</text>'
    "</g></svg>\n"
)


def coverage_percent(report: str) -> float:
    """Lines and branches covered, as a percentage of those that count."""
    root = _ROOT_TAG.search(report)
    totals = dict(_ATTRIBUTE.findall(root.group())) if root else {}
    valid = sum(int(totals.get(f"{kind}-valid", 0)) for kind in ("lines", "branches"))
    covered = sum(int(totals.get(f"{kind}-covered", 0)) for kind in ("lines", "branches"))
    if not valid:
        raise ValueError("The coverage report counts no lines.")
    return 100.0 * covered / valid


def render(percent: float) -> str:
    """The badge for ``percent``."""
    colour = next(colour for minimum, colour in _COLOURS if percent >= minimum)
    return _BADGE.format(text=f"{percent:.2f}%", colour=colour)


def main(argv: list[str]) -> int:
    """Write the badge; non-zero when there is no usable report."""
    if len(argv) != 2:
        logger.error("Usage: coverage_badge.py <coverage.xml> <output.svg>")
        return 2
    try:
        badge = render(coverage_percent(Path(argv[0]).read_text(encoding="utf-8")))
        Path(argv[1]).write_text(badge, encoding="utf-8")
    except (OSError, ValueError) as exc:
        logger.error("Coverage badge not written: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main(sys.argv[1:]))
