"""Native vLLM implementation of Hunyuan dense models (Hy-MT2).

vLLM removed its own Hunyuan implementation in 0.29 and now runs these
models through the Transformers backend. That backend cannot be compiled,
and its dynamic RoPE reads the sequence length back to the CPU on every
step, which makes CUDA graph capture fail. Hunyuan dense is Llama with a
per-head RMSNorm on queries and keys after RoPE, so this builds it from
vLLM's Llama, keeping compilation and CUDA graphs.
"""

import torch

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
)


class HunYuanAttention(LlamaAttention):
    def __init__(self, config, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.use_qk_norm = getattr(config, "use_qk_norm", False)
        if self.use_qk_norm:
            self.query_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.key_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if self.use_qk_norm:  # Hunyuan normalizes after RoPE, unlike Qwen3
            q = self.query_layernorm(q.reshape(-1, self.num_heads, self.head_dim)).reshape(q.shape)
            k = self.key_layernorm(k.reshape(-1, self.num_kv_heads, self.head_dim)).reshape(k.shape)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class HunYuanDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix: str = "", config=None) -> None:
        config = config or vllm_config.model_config.hf_config
        if getattr(config, "use_cla", False):
            raise ValueError("Hunyuan cross-layer attention (use_cla) is not supported")
        super().__init__(vllm_config, prefix=prefix, config=config, attn_layer_type=HunYuanAttention)


class HunYuanDenseV1ForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=HunYuanDecoderLayer)
