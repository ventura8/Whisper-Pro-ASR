"""A per-request clean_audio=true isolates vocals even when ENABLE_VOCAL_SEPARATION is off."""

from unittest import mock

import pytest

from modules.core import utils
from modules.inference.runtime import model_manager


@pytest.fixture(autouse=True)
def _reset_context():
    yield
    utils.THREAD_CONTEXT.clean_audio = None


_CASES = [(True, False, True), (None, True, True), (None, False, False), (False, True, False)]


@pytest.mark.parametrize(("request_flag", "server_default", "isolates"), _CASES)
def test_the_request_flag_decides_and_isolation_is_forced(request_flag, server_default, isolates):
    """clean_audio wins over ENABLE_VOCAL_SEPARATION, and an isolation it asks for is forced."""
    utils.THREAD_CONTEXT.clean_audio = request_flag
    with (
        mock.patch("modules.core.config.ENABLE_VOCAL_SEPARATION", server_default),
        mock.patch.object(model_manager, "run_vocal_isolation_direct", return_value="vocals.wav") as isolate,
        mock.patch.object(model_manager, "check_preemption"),
    ):
        path = model_manager._isolate_vocals_if_needed("mix.wav", "GPU.0", {})
    assert path == ("vocals.wav" if isolates else "mix.wav")
    if isolates:
        isolate.assert_called_once_with("mix.wav", "GPU.0", force=True)
    else:
        isolate.assert_not_called()
