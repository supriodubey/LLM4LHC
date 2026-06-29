"""
Configuration for the Qwen2-based event generator.

This module defines ConfigQwen2, which extends HuggingFace's PretrainedConfig
to carry both the standard Qwen2 transformer hyperparameters (hidden_size,
num_attention_heads, etc.) and project-specific settings needed by the
JetLLM event generator (exp_config, special tokens for physics events).

The configuration is built when loading a pretrained Qwen2 backbone: the
architecture parameters are copied from the original checkpoint and merged
with the JetLLM-specific settings (see construct_model.py).
"""

from src.models.base_config import BaseConfig, EventGenerationConfig

from transformers.configuration_utils import layer_type_validation, PretrainedConfig
from transformers.modeling_rope_utils import RopeParameters


class ConfigQwen2(PretrainedConfig):
    """
    Configuration class for the Qwen2-based particle event generator.

    Inherits all standard Qwen2 transformer parameters (hidden_size,
    num_hidden_layers, num_attention_heads, RoPE settings, sliding window
    attention, etc.) and adds:
      - exp_config: an EventGenerationConfig holding physics-specific options
        such as coordinate system, number of processes/particles, and whether
        to use trigonometric angle representations.
      - special_token: a list of dicts tracking custom tokens (e.g.
        <|event_start|>) that delimit prompt and event regions
        in the input sequence.
    """

    def __init__(
            self,
            # JetLLM-specific: holds physics generation settings (coordinate system,
            # number of particle types, process types, etc.)
            exp_config: BaseConfig | EventGenerationConfig = None,
            vocab_size=151936,
            hidden_size=4096,
            intermediate_size=22016,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=32,
            hidden_act="silu",
            max_position_embeddings=32768,
            initializer_range=0.02,
            rms_norm_eps=1e-6,
            use_cache=True,
            tie_word_embeddings=False,
            rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
            rope_theta=10000.0,
            rope_scaling=None,
            use_sliding_window=False,
            sliding_window=4096,
            max_window_layers=28,
            layer_types: list[str] | None = None,
            attention_dropout=0.0,
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,
            **kwargs
    ):
        self.exp_config: BaseConfig | EventGenerationConfig = exp_config
        # Registry of custom special tokens added for event generation
        # (populated later by add_special_token in construct_model.py)
        self.special_token = []

        # --- Standard Qwen2 transformer hyperparameters ---
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window if use_sliding_window else None
        self.max_window_layers = max_window_layers

        # Grouped-Query Attention: if num_key_value_heads < num_attention_heads,
        # multiple query heads share the same key/value head (GQA).
        # Default: MHA (num_key_value_heads == num_attention_heads).
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_dropout = attention_dropout

        # Per-layer attention type: early layers use full attention, later layers
        # (index >= max_window_layers) can use sliding-window attention to reduce
        # memory for long sequences.  If not provided, auto-derive from settings.
        self.layer_types = layer_types
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention"
                if self.sliding_window is not None and i >= self.max_window_layers
                else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        layer_type_validation(self.layer_types, self.num_hidden_layers)

        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.rope_parameters = rope_parameters

        super().__init__(
            rope_theta = rope_theta,
            rope_scaling = rope_scaling,
            **kwargs
        )

    def add_special_token(self, token_name, token_id):
        """Register a custom special token (e.g. <|event_start|>) if not already present.

        These tokens get learnable embeddings in the model (see
        EventGeneratorQwen2.special_token_embds) and are used to mark
        structural boundaries in the input sequence.
        """
        if len([1 for tok in self.special_token if tok['name'] == token_name]) == 0:
            self.special_token.append({'name': token_name, 'token_id': token_id})

    def to_dict(self):
        """Serialize config to dict, excluding the runtime-only exp_config object."""
        output = super().to_dict()
        output.pop("exp_config", None)
        return output
