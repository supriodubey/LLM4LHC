"""Static-shape Qwen3-VL text attention for the amplitude experiment.

torch.compile of the image runs (Qwen3-VL-2B) hung at the AOT-backward trace in a SymPy
simplification of the attention's ``-1`` views, the problem the cfm_head fixes for Qwen2 in
``src.models.LLM.utils.packed_flash_attention._patch_qwen2_attention_static_shapes``. This module
holds the same fix for ``Qwen3VLTextAttention``. The amplitude experiment calls
``patch_text_attention_static_shapes()`` when an amplitude run with the Qwen3-VL backbone starts;
cfm_head runs keep the stock forward.
"""

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from src.utils.logger import LOGGER


def _qwen3vl_text_attention_forward_static_shapes(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    cache_position=None,
    **kwargs,
):
    """Drop-in replacement for ``Qwen3VLTextAttention.forward``: the cfm_head Qwen2 fix
    (``_patch_qwen2_attention_static_shapes`` in packed_flash_attention.py: explicit head counts instead of ``-1`` in the q/k/v views and the
    output reshape) for the Qwen3-VL text decoder. Without it the image runs
    hang in the same SymPy simplification at AOT-backward trace time (q_proj
    out=2048 vs k_proj / v_proj out=1024, 28 layers). The per-head q_norm /
    k_norm act on the viewed (..., H, head_dim) tensors exactly as in the stock
    forward; the math is identical.
    """
    input_shape = hidden_states.shape[:-1]
    num_q_heads = int(self.config.num_attention_heads)
    num_kv_heads = int(self.config.num_key_value_heads)
    head_dim = int(self.head_dim)

    q_shape = (*input_shape, num_q_heads, head_dim)
    kv_shape = (*input_shape, num_kv_heads, head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(q_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(kv_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(kv_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _qwen3vl_apply_rotary_pos_emb_ref(
        query_states, key_states, cos, sin
    )

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    attention_interface = _qwen3vl_eager_attention_forward_ref
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, num_q_heads * head_dim).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def patch_text_attention_static_shapes():
    """Replace ``Qwen3VLTextAttention.forward`` with the static-shape variant."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextAttention,
        apply_rotary_pos_emb as _stock_apply_rotary_pos_emb,
        eager_attention_forward as _stock_eager_attention_forward,
    )
    global _qwen3vl_apply_rotary_pos_emb_ref, _qwen3vl_eager_attention_forward_ref
    _qwen3vl_apply_rotary_pos_emb_ref = _stock_apply_rotary_pos_emb
    _qwen3vl_eager_attention_forward_ref = _stock_eager_attention_forward

    if getattr(Qwen3VLTextAttention.forward, "_jetllm_static_shapes", False):
        return  # already patched
    _qwen3vl_text_attention_forward_static_shapes._jetllm_static_shapes = True  # type: ignore[attr-defined]
    Qwen3VLTextAttention.forward = _qwen3vl_text_attention_forward_static_shapes
    LOGGER.info(
        "Patched Qwen3VLTextAttention.forward to use explicit num_heads / "
        "num_key_value_heads shapes (eliminates the ``-1`` view divmod chain)."
    )


# Module-private refs filled in by ``patch_text_attention_static_shapes``.
_qwen3vl_apply_rotary_pos_emb_ref = None
_qwen3vl_eager_attention_forward_ref = None
