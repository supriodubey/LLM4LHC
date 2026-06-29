"""
Configuration for the Qwen3-VL backbone used in JetLLM.

This module defines ``ConfigQwen3VL``, the single configuration class that
captures **both** the pretrained Qwen3-VL transformer hyper-parameters and
the experiment-level settings needed by the physics event generator.

In the JetLLM architecture a pretrained vision-language model (Qwen3-VL) is
repurposed as a conditional backbone: the transformer processes a mixed
sequence of text tokens, image tokens (Feynman-diagram images encoded by the
vision encoder), and continuous particle-momentum embeddings.  The
configuration stores the standard transformer dimensions (hidden size,
number of layers/heads, RoPE settings, ...) together with pointers to the
experiment config (``exp_config``) and any special tokens introduced for
event generation (``<|event_start|>``).

When loading from a pretrained Qwen3-VL checkpoint the values are
overwritten by ``construct_model.get_llm``.
"""

from src.models.base_config import BaseConfig, EventGenerationConfig

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import RopeParameters


class ConfigQwen3VL(PretrainedConfig):
    """Configuration for the Qwen3-VL backbone (text + optional vision encoder).

    This is a flat config that doubles as the *text_config* of the original
    Qwen3-VL architecture.  When the full VL model is loaded, the nested
    ``vision_config`` sub-dict configures the ViT-based vision encoder
    (patch size, depths, etc.), while all remaining attributes describe the
    causal language-model trunk.

    Attributes
    ----------
    exp_config : BaseConfig | EventGenerationConfig
        High-level experiment configuration (number of processes, particle
        types, coordinate conventions, etc.).  Excluded from serialisation
        (see ``to_dict``).
    special_token : list[dict]
        Registry of custom tokens added for event generation, each entry
        being ``{"name": <str>, "token_id": <int>}``.
    vision_config : dict | None
        If provided, holds the ViT encoder configuration from the pretrained
        Qwen3-VL checkpoint so that Feynman-diagram images can be processed.
    """

    def __init__(
            self,
            exp_config: BaseConfig | EventGenerationConfig = None,
            # --- Transformer architecture defaults (Qwen3-VL 0.6B) ---
            vocab_size=151936,
            hidden_size=1536,
            intermediate_size=8960,       # SwiGLU FFN hidden dim
            num_hidden_layers=28,
            num_attention_heads=12,
            num_key_value_heads=4,        # GQA: fewer KV heads than Q heads
            head_dim=128,
            hidden_act="silu",
            max_position_embeddings=128000,
            initializer_range=0.02,
            rms_norm_eps=1e-6,
            use_cache=True,
            tie_word_embeddings=False,
            rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            attention_dropout=0.0,
            # --- Special token IDs (populated during model construction) ---
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,
            image_token_id=None,          # Token ID for image placeholders in the input
            video_token_id=None,          # Token ID for video placeholders (unused in JetLLM)
            # --- Vision encoder sub-config (None when running text-only) ---
            vision_config=None,
            **kwargs
    ):
        """Initialise the configuration.

        Parameters
        ----------
        exp_config : BaseConfig | EventGenerationConfig, optional
            Experiment-level config.  When ``None``, it is built later inside
            ``construct_model.get_llm`` from attributes attached to this
            object by the training harness.
        vision_config : dict | Qwen3VLVisionConfig, optional
            Configuration for the ViT vision encoder that processes Feynman-
            diagram images.  Copied from the pretrained checkpoint when
            loading a VL model; left as ``None`` for text-only runs.
        **kwargs
            Forwarded to ``PretrainedConfig.__init__`` (includes
            ``rope_theta`` and ``rope_scaling``).
        """
        self.exp_config: BaseConfig | EventGenerationConfig = exp_config
        self.special_token = []  # Filled by add_special_token() during model construction

        # --- Core transformer dimensions ---
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim

        # Default to multi-head attention (MHA) when GQA key-value heads are
        # not specified.
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_config = vision_config
        self.tie_word_embeddings = tie_word_embeddings
        self.rope_parameters = rope_parameters

        # rope_theta and rope_scaling are handled by PretrainedConfig which
        # stores them and optionally validates / standardises the RoPE setup.
        super().__init__(
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            **kwargs
        )

    def add_special_token(self, token_name, token_id):
        """Register a special token (e.g. ``<|event_start|>``) if not already present.

        Duplicate names are silently ignored so that the method is idempotent.
        """
        if len([1 for tok in self.special_token if tok['name'] == token_name]) == 0:
            self.special_token.append({'name': token_name, 'token_id': token_id})

    def to_dict(self):
        """Serialise to dict, excluding the non-serialisable ``exp_config``."""
        output = super().to_dict()
        output.pop("exp_config", None)
        return output
