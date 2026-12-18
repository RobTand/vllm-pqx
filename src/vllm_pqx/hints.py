"""Resolve advisory compute hints once per leaf at load time."""

import logging
import math
from dataclasses import dataclass
from threading import Lock

from ._runtime import env_with_fallback

DEFAULT_INT8_PREFILL_MAX_K = 5.0
VALID_PREFILL_HINTS = ("auto", "int8", "fp16", "fp8", "bf16")
VALID_PREFILL_TERMS = ("auto", 1, 2)
VALID_DECODE_HINTS = ("auto", "int8", "fp16")
VALID_OUT_DTYPES = ("auto", "fp16", "fp32")
_LOGGED_ONCE = set()
_LOCK = Lock()


@dataclass(frozen=True)
class ResolvedHint:
    prefill: str
    decode: str
    out_dtype: str
    warnings: tuple = ()
    prefill_terms: str | int = "auto"


def reset_logged_warnings():
    with _LOCK:
        _LOGGED_ONCE.clear()


def resolve_compute_hint(hint, *, bits_per_weight, is_mul1=True, has_int8_prefill=False,
                         has_fp8_prefill=False, has_bf16_prefill=False, int8_decode_enabled=False,
                         layer_name="", force_fp32_out=False, logger=None):
    warnings = []

    def warn(field, value, reason):
        key = (field, repr(value), reason)
        with _LOCK:
            if key in _LOGGED_ONCE:
                return
            _LOGGED_ONCE.add(key)
        message = f"{layer_name} {field}={value!r} {reason}".lstrip()
        warnings.append(message)
        (logger or logging.getLogger(__name__)).warning(message)

    if hint is None:
        hint = {}
    if not isinstance(hint, dict):
        warn("compute_hint", hint, "expected an object")
        hint = {}
    for key, value in hint.items():
        if key not in ("prefill_activation", "prefill_activation_terms", "decode_activation", "out_dtype"):
            warn(key, value, "unknown field")

    def read(field, choices):
        value = hint.get(field, choices[0])
        if type(value) in (str, int) and value in choices:
            return value
        warn(field, value, "unknown value")
        return choices[0]

    limit = env_with_fallback("PQX_INT8_PREFILL_MAX_K", "EXL3_INT8_PREFILL_MAX_K", DEFAULT_INT8_PREFILL_MAX_K)
    try:
        max_k = float(limit)
        if not math.isfinite(max_k):
            raise ValueError
    except ValueError:
        warn("PQX_INT8_PREFILL_MAX_K", limit, "using default")
        max_k = DEFAULT_INT8_PREFILL_MAX_K
    raw_flag = env_with_fallback("PQX_INT8_PREFILL", "EXL3_INT8_PREFILL")
    if raw_flag is None:
        flag_enabled = True
    else:
        try:
            flag_enabled = int(raw_flag) != 0
        except ValueError:
            warn("PQX_INT8_PREFILL", raw_flag, "invalid integer; disabling INT8")
            flag_enabled = False
    enabled = is_mul1 and has_int8_prefill and flag_enabled
    auto = "int8" if enabled and bits_per_weight <= max_k else "fp16"
    prefill = read("prefill_activation", VALID_PREFILL_HINTS)
    if prefill == "auto":
        prefill = auto
    elif prefill == "int8" and not (enabled and bits_per_weight <= max_k):
        reason = "INT8 disabled or unavailable" if not enabled else f"K exceeds PQX_INT8_PREFILL_MAX_K ({max_k})"
        warn("prefill_activation", prefill, reason)
        prefill = "fp16"
    elif (prefill == "fp8" and not has_fp8_prefill) or (prefill == "bf16" and not has_bf16_prefill):
        warn("prefill_activation", prefill, "prefill unavailable")
        prefill = auto
    decode = read("decode_activation", VALID_DECODE_HINTS)
    if decode == "int8" and not (is_mul1 and int8_decode_enabled):
        warn("decode_activation", decode, "INT8 disabled or unavailable")
        decode = "fp16"
    out = read("out_dtype", VALID_OUT_DTYPES)
    terms = read("prefill_activation_terms", VALID_PREFILL_TERMS)
    return ResolvedHint(prefill, "fp16" if decode == "auto" else decode,
                        "fp32" if force_fp32_out or out == "fp32" else "fp16", tuple(warnings), terms)
