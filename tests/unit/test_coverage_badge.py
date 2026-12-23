"""The coverage badge drawn by scripts/quality/coverage_badge.py."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quality" / "coverage_badge.py"
_SPEC = importlib.util.spec_from_file_location("coverage_badge", _SCRIPT)
assert _SPEC is not None
assert _SPEC.loader is not None
badge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(badge)

_REPORT = '<?xml version="1.0" ?>\n<coverage lines-valid="{valid}" lines-covered="{covered}" branches-valid="0" branches-covered="0">'


@pytest.fixture(name="files")
def _files(tmp_path, monkeypatch):
    """The report and the badge, in a directory of their own."""
    monkeypatch.setattr(badge, "REPORT", tmp_path / "coverage.xml")
    monkeypatch.setattr(badge, "BADGE", tmp_path / "coverage.svg")
    return badge.REPORT, badge.BADGE


@pytest.mark.parametrize(("covered", "text", "colour"), [(97, "97.00%", "#4b0"), (80, "80.00%", "#a4a61d"), (10, "10.00%", "#e05d44")])
def test_the_badge_shows_the_report(files, covered, text, colour):
    """The percentage and its colour come from the report."""
    report, output = files
    report.write_text(_REPORT.format(valid=100, covered=covered), encoding="utf-8")
    assert badge.main() == 0
    svg = output.read_text(encoding="utf-8")
    assert f"<title>coverage: {text}</title>" in svg
    assert colour in svg


def test_branches_count_too():
    """A report with branch data is measured over both."""
    assert badge.coverage_percent('<coverage lines-valid="6" lines-covered="6" branches-valid="4" branches-covered="0">') == 60.0


def test_no_usable_report_fails(files):
    """The pipeline treats a missing badge as an error, so the script must not write a wrong one."""
    report, output = files
    assert badge.main() == 1
    report.write_text("", encoding="utf-8")
    assert badge.main() == 1
    assert not output.exists()
