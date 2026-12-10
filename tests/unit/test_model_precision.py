"""Tests for modules/core/model_precision.py: /status reports the weights' real precision."""

from unittest import mock

import pytest

from modules.core import model_precision, model_provisioning

_FP16_IR = b"""<?xml version="1.0"?>
<net name="decoder" version="11">
  <layers>
    <layer id="0" name="input_ids" type="Parameter" version="opset1"><data shape="?,?" element_type="i64" /></layer>
    <layer id="1" name="w" type="Const" version="opset1"><data element_type="f16" shape="1280" offset="0" size="2560" /></layer>
    <layer id="2" name="cast" type="Const" version="opset1"><data element_type="f32" shape="1" offset="0" size="4" /></layer>
    <layer id="3" name="idx" type="Const" version="opset1"><data element_type="i32" shape="1" offset="0" size="4" /></layer>
  </layers>
</net>
"""
_INT8_IR = _FP16_IR.replace(b'<data element_type="f16" shape="1280"', b'<data element_type="u8" shape="1280"')
_INT4_IR = _FP16_IR.replace(b'<data element_type="f16" shape="1280"', b'<data element_type="u4" shape="1280"')


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_precision._IR_CACHE.clear()
    yield
    model_precision._IR_CACHE.clear()


def _intel(model_dir):
    return mock.patch.multiple(
        "modules.core.config",
        ASR_ENGINE="INTEL-WHISPER",
        MODEL_ID=str(model_dir),
        COMPUTE_TYPE="int8",
        model_id_for_engine=mock.MagicMock(return_value=str(model_dir)),
    )


@pytest.mark.parametrize(("ir", "expected"), [(_FP16_IR, "fp16"), (_INT8_IR, "int8"), (_INT4_IR, "int4")])
def test_intel_precision_comes_from_the_decoder_ir(tmp_path, ir, expected):
    """The A380 case: an fp16 IR reports fp16, not the CTranslate2 'int8' label."""
    (tmp_path / "openvino_decoder_model.xml").write_bytes(ir)
    with _intel(tmp_path):
        assert model_precision.whisper_compute_type() == expected


def test_intel_ir_with_no_weight_types_falls_back_to_the_name(tmp_path):
    """An IR with only shape and id types says nothing; the directory name is used instead."""
    model_dir = tmp_path / "whisper-large-v3-int8-ov"
    model_dir.mkdir()
    (model_dir / "openvino_decoder_model.xml").write_bytes(b'<data element_type="i64" />')
    with _intel(model_dir):
        assert model_precision.whisper_compute_type() == "int8"


def test_intel_default_cache_before_provisioning_reports_the_export(tmp_path):
    """The default cache directory before download reports the export provisioning fetches."""
    cache_dir = tmp_path / "whisper-openvino"
    with _intel(cache_dir), mock.patch("modules.core.config.OV_CACHE_MODEL_DIR", str(cache_dir)):
        assert model_precision.whisper_compute_type() == "fp16"
    assert "fp16" in model_provisioning.OV_MODEL_ID.lower()


def test_intel_custom_dir_without_ir_or_hint_is_unverified(tmp_path):
    """A custom directory with no IR and no precision in its name is not guessed."""
    with _intel(tmp_path / "my-whisper"):
        assert model_precision.whisper_compute_type() == "unverified"


def test_intel_ir_is_read_once_per_file_version(tmp_path):
    """/status polls; the IR is parsed once and again only when the file changes."""
    ir_path = tmp_path / "openvino_decoder_model.xml"
    ir_path.write_bytes(_FP16_IR)
    real_open = open
    with _intel(tmp_path), mock.patch("builtins.open", side_effect=real_open) as opened:
        model_precision.whisper_compute_type()
        model_precision.whisper_compute_type()
        assert opened.call_count == 1
        ir_path.write_bytes(_INT8_IR + b"\n<!-- re-exported -->\n")
        assert model_precision.whisper_compute_type() == "int8"
        assert opened.call_count == 2


def test_unreadable_ir_falls_back_to_the_name(tmp_path):
    """An IR that cannot be opened is treated like a missing one."""
    model_dir = tmp_path / "whisper-fp32"
    model_dir.mkdir()
    (model_dir / "openvino_decoder_model.xml").write_bytes(_FP16_IR)
    with _intel(model_dir), mock.patch("builtins.open", side_effect=OSError("denied")):
        assert model_precision.whisper_compute_type() == "fp32"


@pytest.mark.parametrize(("quantization", "expected"), [("int8", "int8"), (None, "fp32")])
def test_nemo_engines_report_their_quantization(quantization, expected):
    """Parakeet and Canary report the onnx-asr export they load."""
    with (
        mock.patch.multiple("modules.core.config", ASR_ENGINE="PARAKEET", DEVICE="GPU", COMPUTE_TYPE="int8"),
        mock.patch("modules.core.config_nemo.quantization_for", return_value=quantization) as quantization_for,
    ):
        assert model_precision.whisper_compute_type() == expected
    quantization_for.assert_called_once_with("GPU")


@pytest.mark.parametrize("compute_type", ["float16", "int8", "int8_float16"])
def test_ctranslate2_on_cuda_keeps_the_configured_compute_type(compute_type):
    """Faster-Whisper's compute type is the real setting on CUDA, so it is reported as it is."""
    with mock.patch.multiple("modules.core.config", ASR_ENGINE="FASTER-WHISPER", COMPUTE_TYPE=compute_type, ASR_ENGINE_DEVICE="cuda"):
        assert model_precision.whisper_compute_type() == compute_type


@pytest.mark.parametrize(
    ("compute_type", "expected"), [("float16", "int8"), ("int8_float16", "int8"), ("int8", "int8"), ("float32", "float32")]
)
def test_ctranslate2_on_cpu_reports_the_int8_fallback(compute_type, expected):
    """On CPU, half precision falls back to int8 in the engine factory; /status says so."""
    with mock.patch.multiple("modules.core.config", ASR_ENGINE="WHISPERX", COMPUTE_TYPE=compute_type, ASR_ENGINE_DEVICE="cpu"):
        assert model_precision.whisper_compute_type() == expected


def test_precision_by_engine_covers_a_hybrid_host(tmp_path):
    """A hybrid host reports the OpenVINO unit's precision beside the CTranslate2 one."""
    (tmp_path / "openvino_decoder_model.xml").write_bytes(_FP16_IR)
    with mock.patch.multiple(
        "modules.core.config",
        ASR_ENGINE="FASTER-WHISPER",
        COMPUTE_TYPE="float16",
        ASR_ENGINE_DEVICE="cuda",
        engines_in_use=mock.MagicMock(return_value=["FASTER-WHISPER", "INTEL-WHISPER"]),
        model_id_for_engine=mock.MagicMock(return_value=str(tmp_path)),
    ):
        assert model_precision.precision_by_engine() == {"FASTER-WHISPER": "float16", "INTEL-WHISPER": "fp16"}
        assert model_precision.whisper_compute_type() == "float16"


def test_a_hint_in_a_parent_directory_is_ignored(tmp_path):
    """Only the model directory's own name counts: /models/int8/my-whisper is unverified."""
    with _intel(tmp_path / "int8" / "my-whisper"):
        assert model_precision.whisper_compute_type() == "unverified"


def test_a_byte_typed_input_is_not_a_weight(tmp_path):
    """Only constant layers count: a u8 Parameter does not make an fp16 export int8."""
    ir = _FP16_IR.replace(b'<data shape="?,?" element_type="i64" />', b'<data shape="?,?" element_type="u8" />')
    (tmp_path / "openvino_decoder_model.xml").write_bytes(ir)
    with _intel(tmp_path):
        assert model_precision.whisper_compute_type() == "fp16"


def test_a_failed_read_is_retried(tmp_path):
    """An unreadable IR is not cached: once it can be read, /status reports it."""
    model_dir = tmp_path / "whisper-ov"
    model_dir.mkdir()
    (model_dir / "openvino_decoder_model.xml").write_bytes(_INT8_IR)
    with _intel(model_dir):
        with mock.patch("builtins.open", side_effect=OSError("denied")):
            assert model_precision.whisper_compute_type() == "unverified"
        assert model_precision.whisper_compute_type() == "int8"


@pytest.mark.parametrize(("device", "expected"), [("CPU", "fp32"), ("GPU", "fp16"), ("CUDA", "fp16")])
def test_openai_whisper_reports_its_own_precision(device, expected):
    """openai-whisper runs fp16 except on CPU, whatever the CTranslate2 COMPUTE_TYPE says."""
    with mock.patch.multiple("modules.core.config", ASR_ENGINE="OPENAI-WHISPER", DEVICE=device, COMPUTE_TYPE="int8"):
        assert model_precision.whisper_compute_type() == expected
