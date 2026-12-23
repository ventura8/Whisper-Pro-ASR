"""The coverage badge drawn by scripts/quality/coverage_badge.py."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quality" / "coverage_badge.py"
_SPEC = importlib.util.spec_from_file_location("coverage_badge", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
badge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(badge)

_REPORT = '<?xml version="1.0" ?>\n<coverage lines-valid="{valid}" lines-covered="{covered}" branches-valid="0" branches-covered="0">'


@pytest.mark.parametrize(("covered", "text", "colour"), [(97, "97.00%", "#4b0"), (80, "80.00%", "#a4a61d"), (10, "10.00%", "#e05d44")])
def test_the_badge_shows_the_report(tmp_path, covered, text, colour):
    """The percentage and its colour come from the report."""
    report, output = tmp_path / "coverage.xml", tmp_path / "coverage.svg"
    report.write_text(_REPORT.format(valid=100, covered=covered), encoding="utf-8")
    assert badge.main([str(report), str(output)]) == 0
    svg = output.read_text(encoding="utf-8")
    assert f"<title>coverage: {text}</title>" in svg
    assert colour in svg


def test_branches_count_too():
    """A report with branch data is measured over both."""
    assert badge.coverage_percent('<coverage lines-valid="6" lines-covered="6" branches-valid="4" branches-covered="0">') == 60.0


def test_no_usable_report_fails(tmp_path):
    """The pipeline treats a missing badge as an error, so the script must not write a wrong one."""
    output = tmp_path / "coverage.svg"
    empty = tmp_path / "coverage.xml"
    empty.write_text("", encoding="utf-8")
    assert badge.main([str(empty), str(output)]) == 1
    assert badge.main([str(tmp_path / "missing.xml"), str(output)]) == 1
    assert badge.main([]) == 2
    assert not output.exists()
