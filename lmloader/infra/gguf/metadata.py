"""``GGUFMetadata``：解析结果的结构体，字段即 offload planner 的输入。

新增字段要同步 bump ``gguf_parser.PARSER_SCHEMA``，否则已入库记录不会重算。
"""


class GGUFMetadata:
    def __init__(
        self,
        architecture: str,
        quantization: str,
        parameters: str,
        tensor_count: int,
        kv_count: int,
        context_length: int,
        embedding_length: int,
        feed_forward_length: int,
        attention_head_count: int,
        block_count: int,
        supports_mtp: bool,
        raw_metadata: dict,
        decision_type: str = "",
        vocab_size: int = 0,
        expert_count: int = 0,
        expert_used: int = 0,
        moe_layer_count: int = 0,
        expert_bytes: int = 0,
        layer_bytes: int = 0,
        tail_bytes: int = 0,
        blk_groups: int = 0,
        attention_head_count_kv: int = 0,
        attention_key_length: int = 0,
        attention_value_length: int = 0,
        full_attention_interval: int = 0,
        ssm_conv_kernel: int = 0,
        ssm_state_size: int = 0,
        ssm_group_count: int = 0,
        ssm_inner_size: int = 0,
    ):
        self.architecture = architecture
        self.quantization = quantization
        self.parameters = parameters
        self.tensor_count = tensor_count
        self.kv_count = kv_count
        self.context_length = context_length
        self.embedding_length = embedding_length
        self.feed_forward_length = feed_forward_length
        self.attention_head_count = attention_head_count
        self.block_count = block_count
        self.supports_mtp = supports_mtp
        self.decision_type = decision_type
        self.vocab_size = vocab_size
        self.expert_count = expert_count
        self.expert_used = expert_used
        self.moe_layer_count = moe_layer_count
        self.expert_bytes = expert_bytes
        self.layer_bytes = layer_bytes
        self.tail_bytes = tail_bytes
        self.blk_groups = blk_groups
        self.attention_head_count_kv = attention_head_count_kv
        self.attention_key_length = attention_key_length
        self.attention_value_length = attention_value_length
        self.full_attention_interval = full_attention_interval
        self.ssm_conv_kernel = ssm_conv_kernel
        self.ssm_state_size = ssm_state_size
        self.ssm_group_count = ssm_group_count
        self.ssm_inner_size = ssm_inner_size
        self.raw_metadata = raw_metadata

    @property
    def is_moe(self) -> bool:
        # Both halves must be present: a converter that omits expert_count but
        # still stores `.exps.` tensors (or the reverse) leaves the offload
        # planner without a per-expert byte cost, so it must fall back to dense
        # handling rather than guess.
        return self.expert_count > 0 and self.expert_bytes > 0

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "quantization": self.quantization,
            "parameters": self.parameters,
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "context_length": self.context_length,
            "embedding_length": self.embedding_length,
            "feed_forward_length": self.feed_forward_length,
            "attention_head_count": self.attention_head_count,
            "block_count": self.block_count,
            "supports_mtp": self.supports_mtp,
            "decision_type": self.decision_type,
            "vocab_size": self.vocab_size,
            "expert_count": self.expert_count,
            "expert_used": self.expert_used,
            "moe_layer_count": self.moe_layer_count,
            "expert_bytes": self.expert_bytes,
            "layer_bytes": self.layer_bytes,
            "tail_bytes": self.tail_bytes,
            "blk_groups": self.blk_groups,
            "attention_head_count_kv": self.attention_head_count_kv,
            "attention_key_length": self.attention_key_length,
            "attention_value_length": self.attention_value_length,
            "full_attention_interval": self.full_attention_interval,
            "ssm_conv_kernel": self.ssm_conv_kernel,
            "ssm_state_size": self.ssm_state_size,
            "ssm_group_count": self.ssm_group_count,
            "ssm_inner_size": self.ssm_inner_size,
        }
