"""量化类型表：ggml 枚举 ID → 名称，含 Bonsai 三元类型的 import 期补注册。

gguf<=0.19 不认识 ID 141-144，``GGUFReader`` 解析张量表时会直接抛错，
所以补注册必须在 import 时发生一次。
"""

_BONSAI_QUANT_MAP = {
    141: "PQ2_0_TERNARY",
    142: "PQ2_0_TERNARY",
    143: "TL1_TERNARY",
    144: "TL2_TERNARY",
}

# Approximate block/type sizes for Bonsai ternary types. Used only for tensor
# offset math during metadata parsing (tensor data is never read), so exact
# values are not required here.
_BONSAI_QUANT_SIZES = {
    141: (256, 32),
    142: (256, 32),
    143: (256, 64),
    144: (256, 64),
}

_TERNARY_TENSOR_TYPES = {
    "PQ2_0_TERNARY", "TL1_TERNARY", "TL2_TERNARY",
    "TQ1_0", "TQ2_0", "I2_S", "TL1", "TL2",
}

# Tensor-level "special" quantizations that general.file_type reports only
# approximately (mixed-quant files such as NVFP4-Q4_K_M often carry
# file_type=Q8_K while the bulk of the weights are NVFP4/MXFP4). When any of
# these is found on a tensor, it wins over the file_type label.
_SPECIAL_TENSOR_TYPES = _TERNARY_TENSOR_TYPES | {"MXFP4", "NVFP4"}


def _register_bonsai_types():
    """Extend GGMLQuantizationType and GGML_QUANT_SIZES with Bonsai ternary IDs.

    gguf<=0.19 does not know IDs 141-144; GGUFReader raises
    "np.uint32(142) is not a valid GGMLQuantizationType" when parsing the tensor
    list, which breaks parsing of Bonsai models entirely. Runs once at import.
    """
    from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES

    for value, name in _BONSAI_QUANT_MAP.items():
        if value in GGMLQuantizationType._value2member_map_:
            continue
        # GGMLQuantizationType is an IntEnum: create the member via int.__new__
        member = int.__new__(GGMLQuantizationType, value)
        member._name_ = name
        member._value_ = value
        GGMLQuantizationType._value2member_map_[value] = member
        GGMLQuantizationType._member_map_[name] = member
        if name not in GGMLQuantizationType._member_names_:
            GGMLQuantizationType._member_names_.append(name)
        GGML_QUANT_SIZES.setdefault(member, _BONSAI_QUANT_SIZES[value])


_register_bonsai_types()


def _file_type_to_quant(file_type: int) -> str:
    # Aligned with gguf>=0.19 GGMLQuantizationType IDs (llama.cpp enum).
    quant_map = {
        0: "F32",
        1: "F16",
        2: "Q4_0",
        3: "Q4_1",
        6: "Q5_0",
        7: "Q5_1",
        8: "Q8_0",
        9: "Q8_1",
        10: "Q2_K",
        11: "Q3_K",
        12: "Q4_K",
        13: "Q5_K",
        14: "Q6_K",
        15: "Q8_K",
        16: "IQ2_XXS",
        17: "IQ2_XS",
        18: "IQ3_XXS",
        19: "IQ1_S",
        20: "IQ4_NL",
        21: "IQ3_S",
        22: "IQ2_S",
        23: "IQ4_XS",
        24: "I8",
        25: "I16",
        26: "I32",
        27: "I64",
        28: "F64",
        29: "IQ1_M",
        30: "BF16",
        34: "TQ1_0",
        35: "TQ2_0",
        39: "MXFP4",
        40: "NVFP4",
        41: "Q1_0",
    }
    result = quant_map.get(file_type)
    if result:
        return result
    bonsai = _BONSAI_QUANT_MAP.get(file_type)
    if bonsai:
        return bonsai
    return f"CUSTOM_{file_type}"


def _format_parameters(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.1f}B"
    elif count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    elif count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)
