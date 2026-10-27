"""
Configuration classes for the LLM-based event generation models.

These configs are passed to the LLM factory functions (construct_model.py) and control
how the model is built: which embedding strategy to use, whether to train from scratch
or fine-tune a pretrained LLM, and coordinate system settings.
"""

from dataclasses import dataclass

from src.utils.coordinates import BaseCoordinates

@dataclass
class VectorEmbeddingConfig:
    """Settings for how particle 4-momenta are embedded into the LLM's token space."""
    use_vector_embedding: bool = True                    # Use continuous momentum embedding (vs discrete tokens)
    add_process_token_to_momentum_token: bool = False    # Whether to fuse process info into momentum embeddings
    num_particles: int = 0                               # Max number of particles per event
    num_processes: int = 0                               # Number of distinct physics processes


@dataclass
class MassAdapterConfig:
    """Settings for the optional continuous scalar-parameter conditioning.

    See :class:`src.models.LLM.mass_adapter.MassAdapter`. When ``enabled`` is
    False the adapter is not constructed and every other field is ignored.
    """
    enabled: bool = False
    mlp_bottleneck_dim: int = 128      # Width of the adapter MLP's inner layer (capacity knob; the output dim is the backbone hidden_size and is wired automatically)
    mass_reference: float = 100.0      # Divisor applied to raw mz (GeV) before the MLP
    replace_process_embedding: bool = True  # If True, skip the categorical process_embedding injection


@dataclass
class ParticleAdapterConfig:
    """Quantum numbers per momentum slot (amplitude experiment); see
    :class:`src.models.LLM.particle_adapter.ParticleAdapter`. When ``enabled`` is
    False the adapter is not constructed and the other fields are unused."""
    enabled: bool = False
    mlp_bottleneck_dim: int = 128      # the MassAdapter-shaped MLP's inner width
    log_alpha_s: bool = False          # standardised log alpha_s next to the quantum numbers
    gated: bool = False                # learnable scalar gate on the added vector, initialised at 0


@dataclass
class DiagramTokenConfig:
    """Settings for the optional per-process Feynman-diagram conditioning.

    See :class:`src.networks.diagram_encoder.DiagramEncoder`. When ``enabled``
    is False the encoder is not constructed and every other field is ignored.

    The encoder injects an additive per-process vector at the same
    ``proc_pos_*`` slot used by ``process_embedding`` and ``mass_adapter``;
    no new collate / static-data field is introduced. Co-located writes
    are summed (both use ``index_put(accumulate=True)``).
    """
    enabled: bool = False
    # Per-process diagram-file paths discovered by the experiment's
    # init_data (mirrors image-paths discovery): one entry per loaded
    # process keyed by global proc_id. The model factory feeds this
    # dict to DiagramSet.from_per_process_files.
    diagram_paths: dict | None = None
    # Legacy fallback: a single aggregate JSON file produced by an old
    # version of data/parton/generate_diagram_jsons.py. Only consulted
    # when diagram_paths is None. Will be deprecated.
    diagrams_path: str | None = None
    # "pooled":          one attention-pooled token injected at proc_pos_* (co-located with process_embedding).
    # "per_diagram":     D_count(p) tokens injected at distinct slots between <|event_start|> and <|event|>;
    #                    requires a <|diagram|> special token in the prompt template.
    # "pooled_external": one attention-pooled token at proc_pos_*; the encoder bypasses the GNN
    #                    and sees only the external particles (initial / final state) with their
    #                    incoming/outgoing direction — analogous to a process-text embedding.
    mode: str = "pooled"
    num_layers: int = 3
    num_heads: int = 4
    laplacian_pe_dim: int = 8
    dropout: float = 0.0
    # How edge labels (signed-PDG particle id on each propagator) enter the
    # graph-transformer attention. Only meaningful for the GNN modes
    # ("pooled", "per_diagram"); ignored by "pooled_external" (no GNN).
    # "bias":    per-head scalar additive attention bias only (original).
    # "bias_kv": scalar bias PLUS the edge label as a full hidden-size vector
    #            added into the attention keys and values (shared across
    #            layers), so the exchanged-particle identity is written into
    #            node content, not just the attention weights.
    edge_feature_mode: str = "bias"
    # Precision the diagram encoder computes in. Only meaningful when
    # ``enabled=True``.
    # "backbone": follow ``backend.model_dtype.backbone`` (bfloat16 by
    #             default) — current behavior, cast with the transformer body.
    # "float32":  keep the encoder parameters in float32 for numerical
    #             stability (the output is cast back to the embedding-stream
    #             dtype at the injection boundary, mirroring the mass adapter).
    compute_dtype: str = "backbone"
    # When True (default) and ``enabled=True``, the diagram encoder
    # replaces the categorical one-hot ``process_embedding`` at
    # ``proc_pos_*`` so the model can rely on graph / set-encoder features
    # instead of a free per-proc lookup. Mirrors
    # :attr:`MassAdapterConfig.replace_process_embedding`. If both are
    # set, mass_adapter still wins (it owns the slot first).
    replace_process_embedding: bool = True

class BaseConfig:
    """
    Base configuration shared by all LLM-based generative models.

    This is not a Hydra config — it's an internal Python object assembled by the experiment
    from the Hydra config dict and passed to the model factory.
    """
    def __init__(
            self,
            coordinates: BaseCoordinates = None,
            vector_embedding_config: VectorEmbeddingConfig = VectorEmbeddingConfig(),
            mass_adapter_config: MassAdapterConfig = None,
            diagram_token_config: DiagramTokenConfig = None,
            special_token = None,
            particle_adapter_config: "ParticleAdapterConfig | None" = None,
            angles_to_trigonometry:bool=False,
            coordinates_num_angles:int=0,
            momentum_extra_features:int=0,
            alpha_s_token:bool=False,
            type_vectors:bool=False,           # amplitude.type_vectors
            onehot_type_vectors:bool=True,     # amplitude.onehot_type_vectors
            onehot_process_vector:bool=True,   # amplitude.onehot_process_vector
            from_scratch=False,
            use_usr_prompt=False,
            **kwargs
    ):
        self.coordinates = coordinates                      # Coordinate system (e.g. LogPtPhiEtaLogM2)
        self.special_token = special_token if special_token is not None else []  # List of special tokens (e.g. BOS, process tokens)
        self.vector_embedding_config = vector_embedding_config
        self.mass_adapter_config = mass_adapter_config if mass_adapter_config is not None else MassAdapterConfig()
        self.diagram_token_config = diagram_token_config if diagram_token_config is not None else DiagramTokenConfig()
        self.particle_adapter_config = (particle_adapter_config if particle_adapter_config is not None
                                        else ParticleAdapterConfig())
        # Filled at experiment init when ``diagram_token_config.enabled`` is True
        # (carries the loaded DiagramSet from disk into the model factory).
        # Not in the @dataclass because DiagramSet holds large tensors that
        # shouldn't be pickled into the config snapshot.
        self.diagram_token_diagrams = None
        self.angles_to_trigonometry = angles_to_trigonometry # Expand angles to sin/cos
        self.coordinates_num_angles = coordinates_num_angles # Number of angular components
        self.momentum_extra_features = momentum_extra_features  # Per-particle scalars after (E, px, py, pz)
        self.alpha_s_token = alpha_s_token                  # log alpha_s of the event at <|event_start|> (amplitude)
        # amplitude.type_vectors (type vectors for text encodings):
        # with a prompt, add the particle-type vectors at every momentum slot as the one-hot encoding does
        self.type_vectors = type_vectors
        # amplitude.onehot_type_vectors (one-hot without type vectors):
        # without a prompt, whether the particle-type vectors are added (true = the one-hot encoding)
        self.onehot_type_vectors = onehot_type_vectors
        # amplitude.onehot_process_vector (species only):
        # without a prompt, whether the process vector is added at <|event_start|> (true = the one-hot encoding)
        self.onehot_process_vector = onehot_process_vector
        self.from_scratch = from_scratch                    # If True, don't load pretrained LLM weights
        self.use_usr_prompt = use_usr_prompt                # If True, prepend a text prompt to the sequence

    def add_special_token(self, token_name, token_id):
        """Register a special token (e.g. BOS) if not already present."""
        if len([1 for tok in self.special_token if tok['name'] == token_name]) == 0:
            self.special_token.append(
                {
                    'name': token_name,
                    'token_id': token_id
                }
            )


class EventGenerationConfig(BaseConfig):
    """Configuration specifically for event generation experiments (convenience subclass)."""
    def __init__(
            self,
            vector_embedding_config: VectorEmbeddingConfig = VectorEmbeddingConfig(),
            mass_adapter_config: MassAdapterConfig = None,
            diagram_token_config: DiagramTokenConfig = None,
            special_token = None,
            particle_adapter_config: "ParticleAdapterConfig | None" = None,
            from_scratch=False,
            use_usr_prompt=False,
            **kwargs
    ):
        super().__init__(
            special_token = special_token,
            vector_embedding_config = vector_embedding_config,
            mass_adapter_config = mass_adapter_config,
            diagram_token_config = diagram_token_config,
            particle_adapter_config = particle_adapter_config,
            from_scratch = from_scratch,
            use_usr_prompt=use_usr_prompt,
            **kwargs
        )
