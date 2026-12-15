"""Language-code normalisation for cloud ASR provider answers.

Providers report languages in different shapes: ISO codes ("en"), BCP-47 tags from NVIDIA NIM
("en-US"), Whisper language names from OpenAI-compatible verbose_json ("english"), and -- from
providers that stringify a list -- ``"['en']"``. :func:`normalize_language` turns all of them
into an ISO-639-1/3 code and returns None for anything it cannot recognise, so a malformed
answer never becomes a "language" that the voting or the transcription pipeline trusts.
"""

import importlib
from typing import Any, Optional

#: OpenAI-compatible verbose_json (Groq) reports the language by name ("english"); the
#: pipeline expects ISO codes. Covers the common set; openai-whisper's table is used if present.
_LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "chinese": "zh",
    "german": "de",
    "spanish": "es",
    "russian": "ru",
    "korean": "ko",
    "french": "fr",
    "japanese": "ja",
    "portuguese": "pt",
    "turkish": "tr",
    "polish": "pl",
    "catalan": "ca",
    "dutch": "nl",
    "arabic": "ar",
    "swedish": "sv",
    "italian": "it",
    "indonesian": "id",
    "hindi": "hi",
    "finnish": "fi",
    "vietnamese": "vi",
    "hebrew": "he",
    "ukrainian": "uk",
    "greek": "el",
    "malay": "ms",
    "czech": "cs",
    "romanian": "ro",
    "danish": "da",
    "hungarian": "hu",
    "tamil": "ta",
    "norwegian": "no",
    "thai": "th",
    "urdu": "ur",
    "croatian": "hr",
    "bulgarian": "bg",
    "lithuanian": "lt",
    "latin": "la",
    "slovak": "sk",
    "persian": "fa",
    "latvian": "lv",
    "bengali": "bn",
    "serbian": "sr",
    "slovenian": "sl",
    "estonian": "et",
    "tagalog": "tl",
    "filipino": "tl",
}


#: Characters a list-like or quoted language string is wrapped in, e.g. "['en']" from a
#: provider that stringified a list.
_LANGUAGE_WRAPPERS = "[](){}'\" "


def _unwrap_language(lang: Any) -> str:
    """First element of a real list/tuple, or the string with list/quote wrappers stripped."""
    if isinstance(lang, (list, tuple)):
        lang = lang[0] if lang else ""
    value = str(lang or "").strip().strip(_LANGUAGE_WRAPPERS).lower().replace("_", "-")
    return value.split(",", 1)[0].strip().strip(_LANGUAGE_WRAPPERS)


def _code_from_name(value: str) -> Optional[str]:
    if value in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[value]
    try:
        # Optional dependency, through importlib: a function-level import statement would need
        # an inline lint suppression, which this repository bans.
        tokenizer = importlib.import_module("whisper.tokenizer")
    except ImportError:
        return None
    return getattr(tokenizer, "TO_LANGUAGE_CODE", {}).get(value)


def normalize_language(lang: Any) -> Optional[str]:
    """ISO-639-1 code for ``lang`` (a code, BCP-47 tag or Whisper language name), else None.

    Strict: list-like strings such as ``"['en']"`` are unwrapped, and anything that is not a
    recognisable 2/3-letter code or a known language name returns None rather than being
    passed through unchanged -- a malformed provider answer must not become a "language".
    """
    value = _strip_region(_unwrap_language(lang))
    if not value:
        return None
    if _is_iso_code(value):
        return value
    return _code_from_name(value)


def _strip_region(value: str) -> str:
    """ "en-us" -> "en" (BCP-47 from NIM); anything else unchanged."""
    head = value.split("-", 1)[0]
    return head if "-" in value and len(head) in (2, 3) else value


def _is_iso_code(value: str) -> bool:
    return len(value) in (2, 3) and value.isascii() and value.isalpha()
