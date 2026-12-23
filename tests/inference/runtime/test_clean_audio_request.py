"""A per-request clean_audio=true isolates vocals even when ENABLE_VOCAL_SEPARATION is off."""

from unittest import mock

import pytest

from modules.core import utils
from modules.inference.runtime import model_manager

_CASES = [(True, False, True), (None, True, True), (None, False, False), (False, True, False)]


def test_separated_vocals_are_leased_before_the_task_can_pause():
    """The priority task behind a pause purges the cache these vocals are in."""
    calls = mock.Mock()
    calls.hold.side_effect = lambda path: path
    with (
        mock.patch.object(model_manager, "will_isolate_vocals", return_value=True),
        mock.patch.object(model_manager, "run_vocal_isolation_direct", return_value="vocals.wav"),
        mock.patch.object(model_manager, "check_preemption", calls.pause),
    ):
        assert model_manager._isolate_vocals_if_needed("mix.wav", "GPU.0", {}, calls.hold) == "vocals.wav"
    assert calls.mock_calls == [mock.call.pause(), mock.call.hold("vocals.wav"), mock.call.pause()]


@pytest.mark.parametrize(("request_flag", "server_default", "isolates"), _CASES)
def test_the_request_flag_decides_and_isolation_is_forced(request_flag, server_default, isolates, monkeypatch):
    """clean_audio wins over ENABLE_VOCAL_SEPARATION, and an isolation it asks for is forced."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "clean_audio", request_flag, raising=False)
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
