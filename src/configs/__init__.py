"""Configuration dataclasses for the JetLLM framework.

These dataclasses document the config surface used across training,
evaluation, backend setup, and plotting: the available fields, their types,
and default values. They are a typed reference for the YAML files in
``config/``. The runtime reads the composed OmegaConf object directly; the
dataclasses are not registered as Hydra structured schemas, so a key omitted
from YAML falls back to the literal default in the reading code, not to the
dataclass default.
"""

from src.configs.training import TrainingConfig
from src.configs.evaluation import EvaluationConfig
from src.configs.backend import BackendConfig
from src.configs.plotting import PlottingConfig
