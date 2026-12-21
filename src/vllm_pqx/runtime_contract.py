"""UTQ1 byte and dispatch accounting for checkpoint planners (pure stdlib, zero torch)."""

from .spec_ext import UTQ1_K2, LEGACY_TRELLIS_FORMATS, NATIVE_FORMATS, QUANT_FORMAT_UTQ1, TILE, require

NATIVE_FP_ABI_VERSION = 1
DECODE_M_THRESHOLD = 8
HW_FP8_M_THRESHOLD = 32
HW_FP4_M_THRESHOLD = 64

# Canonical silicon capability table (published via UTQ1_RUNTIME_CONTRACT["silicon_profiles"]).
# Runtime dispatch detects hardware dynamically via driver/device properties (zero hardcoded hostnames).
SILICON_PROFILES = {
    "sm_121a": {
        "arch": "sm_121a",
        "backend": "cuda",
        "is_uma": True,
        "has_hw_fp4": True,
        "has_hw_mxfp4": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "hw_fp4_gemm"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_120": {
        "arch": "sm_120",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp4": True,
        "has_hw_mxfp4": True,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "hw_fp4_gemm"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "hw_fp4_gemm"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_89": {
        "arch": "sm_89",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_86": {
        "arch": "sm_86",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_80": {
        "arch": "sm_80",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "gfx1201": {
        "arch": "gfx1201",
        "backend": "rocm",
        "is_uma": False,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "gfx1151": {
        "arch": "gfx1151",
        "backend": "rocm",
        "is_uma": True,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "apple_metal": {
        "arch": "apple_metal",
        "backend": "metal",
        "is_uma": True,
        "has_hw_fp4": False,
        "has_hw_mxfp4": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": {
            "utq1": {"decode": "utq1_gemv", "prefill": "utq1_mma"},
            "nvfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "mxfp4": {"decode": "w4a16_gemv", "prefill": "w4a16_dequant_blas"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "mxfp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
}

SLAB_ALIGNMENT = 256
SHARED_SLAB_BYTES = 128 * 1024 * 1024
MAX_UTQ1_PLAN_LEAVES = 4
LEGACY_LINEAR_RESIDENT_MARKER_BYTES = 4
_LEGACY_CODEC_ALIASES = frozenset((*LEGACY_TRELLIS_FORMATS, "mul1"))
_PLAIN_CODEC_ALIASES = frozenset(("bf16",))

UTQ1_RUNTIME_CONTRACT = {
    "schema": "vllm_pqx.utq1_runtime_contract.v1",
    "abi_version": 1,
    "codec": "utq1",
    "tile_size": TILE,
    "k2": UTQ1_K2,
    "activation_contract": "fp16_unquantized",
    "activation_dtypes": ("fp16", "bf16"),
    "wire_payload_scope": "physical_tensor_payload",
    "leaf": {
        "trellis_bytes": "K*N*k2/16",
        "trellis_bytes_per_elem_per_k2": (1, TILE),
        "scale_bytes": "2*(K+N)",
        "scale_bytes_per_dim": 2,
        "marker_bytes": 4,
        "resident_marker_bytes": 0,
        "bias_bytes": "N*itemsize(bias_dtype)",
        "bias_itemsize_by_dtype": {"FP16": 2, "BF16": 2, "FP32": 4},
    },
    "moe": {
        "device_tables": {
            "addresses": {"dtype": "I64", "shape": ("E", "R", 3), "bytes": "24*E*R",
                          "bytes_per_local_expert_role": 24},
            "roles": {"dtype": "I32", "shape": ("E", "R", 6), "bytes": "24*E*R",
                      "bytes_per_local_expert_role": 24},
            "cohort_order": {"dtype": "I32", "shape": ("E",), "bytes": "4*E",
                             "bytes_per_local_expert": 4},
            "g2l": {"dtype": "I64", "shape": ("E_global",), "bytes": "8*E_global",
                    "bytes_per_global_expert": 8},
            "coefficients": {
                "bytes_per_local_expert_role": 48,
                "bytes_per_local_expert": 4,
                "bytes_per_global_expert": 8,
            },
        },
        "slab": {"slot_alignment": SLAB_ALIGNMENT, "base_slack_per_allocation": SLAB_ALIGNMENT,
                 "shared_limit": SHARED_SLAB_BYTES,
                 "order": ("local_expert_id", "gate_up_down", "trellis_su_sv")},
        "empty_rank_bytes": 0,
        "native_experts_admitted": True,
        "mixed_codecs_admitted": True,
    },
    "stacked_linear": {
        "max_utq_leaves_per_plan": MAX_UTQ1_PLAN_LEAVES,
        "allowed_plain_sibling_dtypes": ("BF16",),
        "packed_native_admitted": True,
        "legacy_plus_plain_without_utq_admitted": False,
        "legacy_leaf_resident_marker_bytes": LEGACY_LINEAR_RESIDENT_MARKER_BYTES,
        "legacy_sibling_buffers": {
            "condition": "any_legacy_leaf_in_fused_reconstruct_or_ext_rates",
            "buffers": {
                "_pqx_suh_abs": {"dtype": "FP32", "shape": ("K_pad",), "bytes_per_k_pad": 4},
                "_pqx_suh_max": {"dtype": "FP32", "shape": (), "fixed_bytes": 4},
                "_pqx_suh_norm": {"dtype": "FP32", "shape": ("K_pad",), "bytes_per_k_pad": 4},
            },
            "total_bytes_formula": "8*K_pad + 4",
            "bytes_per_k_pad": 8,
            "fixed_scalar_bytes": 4,
        },
    },
    "resident_census": {
        "api": "vllm_pqx.ops.resident_tensors",
        "default_recurse": True,
        "deduplicates_storage": True,
    },
    "dispatch": {
        "gate_scope": "bind_time_static_route_census",
        "route_census_api": "vllm_pqx.ops.utq1_route_census",
        "counter_scope": "eager_plugin_forward_calls_excluding_warmup",
        "fields": ("native", "fallback", "plain"),
        "counter_api": "vllm_pqx.ops.utq1_dispatch_counts",
        "route_taxonomy": {
            "native": ("utq1", "fused", "ext_rates", "ext_rates_reconstruct", "ext_rates_wide", "moe_native"),
            "fallback": ("fp32_fallback", "reconstruct"),
            "plain": ("bf16",),
        },
        "ring_embedding_scope": "excluded_from_route_census",
    },
    "native_dispatch": {
        "abi_version": NATIVE_FP_ABI_VERSION,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "hw_fp4_m_threshold": HW_FP4_M_THRESHOLD,
        "formats": ("nvfp4", "mxfp4", "fp8_e4m3", "mxfp8_e4m3"),
        "hw_fp8_formats": ("fp8_e4m3_channel",),
        "hw_fp4_formats": ("nvfp4",),
        "hw_mxfp4_formats": ("mxfp4",),
        "bucket_b_table_bytes_per_expert": 128,
        "bucket_b_g2l_bytes_per_global_expert": 4,
        "bucket_b_decode_capture_safe": True,
        "bucket_b_prefill_capture_safe": False,
        "bucket_c_capture_safe": False,
    },
    "silicon_profiles": SILICON_PROFILES,
    "workspace_scope": "separate_from_resident_weights",
}


def utq1_leaf_bytes(k, n, k2, *, bias_itemsize=0, wire=False):
    require(type(k) is type(n) is type(k2) is int and k > 0 and n > 0 and k % TILE == n % TILE == 0
            and k2 in UTQ1_K2 and bias_itemsize in (0, 2, 4), "invalid UTQ1 byte inventory")
    return k * n * k2 // TILE + 2 * (k + n) + n * bias_itemsize + (
        UTQ1_RUNTIME_CONTRACT["leaf"]["marker_bytes"] if wire else 0)


def utq1_moe_table_bytes(e, roles, global_e):
    require(type(e) is type(roles) is type(global_e) is int and 0 <= e <= global_e and roles in (2, 3),
            "invalid UTQ1 MoE byte inventory")
    return 48 * e * roles + 4 * e + 8 * global_e if e else 0


def native_fp_moe_table_bytes(e_bucket_b, global_e):
    """Exact GPU metadata bytes of WS-16 NativeFpMoeDevicePlan (128 * E_B entry table + 4 * E_global int32 map)."""
    require(type(e_bucket_b) is type(global_e) is int and 0 <= e_bucket_b <= global_e,
            "invalid native_fp MoE byte inventory")
    return 128 * e_bucket_b + 4 * global_e if e_bucket_b else 0


def legacy_stack_rescale_buffer_bytes(k_pad, *, has_legacy_peak):
    """Resident bytes added by PqxLinearMethod rescale buffers (_pqx_suh_abs/_max/_norm)."""
    require(type(k_pad) is int and k_pad > 0 and type(has_legacy_peak) is bool,
            "invalid legacy rescale buffer inventory")
    return 8 * k_pad + 4 if has_legacy_peak else 0


_NATIVE_CODEC_ALIASES = frozenset((*NATIVE_FORMATS, "fp8_e4m3_channel", "fp8_e4m3_block"))


def stacked_launch_structure(codecs):
    """Return runtime eligibility and launch breakdown for an ordered stacked-linear codec tuple.

    Mirrors PqxConfig._linear (config.py) and utq1_stack_leaves (stacked_linear.py).
    """
    items = tuple(codecs)
    require(bool(items) and all(isinstance(c, str) for c in items), "stacked codecs must be non-empty strings")
    native = [c for c in items if c in _NATIVE_CODEC_ALIASES]
    utq = [c for c in items if c == QUANT_FORMAT_UTQ1]
    legacy = [c for c in items if c in _LEGACY_CODEC_ALIASES]
    plain = [c for c in items if c in _PLAIN_CODEC_ALIASES]
    unknown = [c for c in items if c not in _NATIVE_CODEC_ALIASES and c != QUANT_FORMAT_UTQ1
               and c not in _LEGACY_CODEC_ALIASES and c not in _PLAIN_CODEC_ALIASES]
    if unknown:
        return {"admitted": False, "reason": f"unknown_codecs:{','.join(sorted(set(unknown)))}",
                "utq_plans": 0, "legacy_leaves": 0, "plain_slots": 0, "native_leaves": 0}
    if len(utq) > MAX_UTQ1_PLAN_LEAVES:
        return {"admitted": False, "reason": "utq_leaves_exceed_plan_max",
                "utq_plans": 0, "legacy_leaves": len(legacy), "plain_slots": len(plain),
                "native_leaves": len(native)}
    if legacy and plain and not utq and not native:
        return {"admitted": False, "reason": "legacy_plus_plain_without_utq_not_admitted",
                "utq_plans": 0, "legacy_leaves": len(legacy), "plain_slots": len(plain), "native_leaves": 0}
    return {
        "admitted": True,
        "reason": None,
        "utq_plans": 1 if utq else 0,
        "legacy_leaves": len(legacy),
        "plain_slots": len(plain),
        "native_leaves": len(native),
    }


def stacked_codec_set_admitted(codecs):
    return stacked_launch_structure(codecs)["admitted"]


def aligned_slab_slot(size):
    return -(-size // SLAB_ALIGNMENT) * SLAB_ALIGNMENT


def moe_slab_capacity(remaining, need, shared_limit):
    return max(min(remaining, shared_limit), need)


def utq1_moe_slab_bytes(plane_sizes):
    """Compute full backing storage from ordered, unaligned plane byte lengths."""
    slots = [aligned_slab_slot(size) for size in plane_sizes]
    remaining = sum(n for n in slots if n <= SHARED_SLAB_BYTES)
    total = free = 0
    for need in slots:
        if need > SHARED_SLAB_BYTES:
            total += need + SLAB_ALIGNMENT
            continue
        if need > free:
            free = moe_slab_capacity(remaining, need, SHARED_SLAB_BYTES)
            total += free + SLAB_ALIGNMENT
        free -= need
        remaining -= need
    return total
