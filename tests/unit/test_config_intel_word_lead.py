"""INTEL_WORD_LEAD_SEC: the steady DTW lead added back to INTEL word times."""

import importlib
import os
import re
from pathlib import Path
from unittest import mock

import pytest

from modules.core import config_intel


@pytest.fixture(autouse=True)
def _reload_after():
    yield
    importlib.reload(config_intel)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 0.17), ("", 0.17), ("0", 0.0), ("0.12", 0.12), ("0.5", 0.5), ("0.51", 0.17), ("-0.1", 0.17), ("late", 0.17), ("nan", 0.17)],
)
def test_lead_parses_and_refuses_meaningless_values(raw, expected):
    """0 turns the correction off; values outside 0-0.5 s fall back to the default."""
    env = {key: value for key, value in os.environ.items() if key != "INTEL_WORD_LEAD_SEC"}
    if raw is not None:
        env["INTEL_WORD_LEAD_SEC"] = raw
    with mock.patch.dict(os.environ, env, clear=True):
        reloaded = importlib.reload(config_intel)
    assert reloaded.INTEL_WORD_LEAD_SEC == pytest.approx(expected)


def test_compose_forwards_the_lead_with_the_code_default():
    """docker-compose.yml forwards the setting, defaulting to what config_intel defaults to."""
    text = (Path(__file__).resolve().parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    match = re.search(r"- INTEL_WORD_LEAD_SEC=\$\{INTEL_WORD_LEAD_SEC:-([^}]*)\}", text)
    assert match is not None
    assert float(match.group(1)) == pytest.approx(0.17)
