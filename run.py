"""
Main entry point for JetLLM experiments.

Uses Hydra for configuration management. Experiment types (e.g. "parton", "dy")
are looked up in a registry and instantiated from the merged YAML config.

Usage:
    python run.py                          # uses config/default.yaml
    python run.py --config-name=dy_prompt  # uses config/dy_prompt.yaml
    python run.py training.epochs=100      # override individual settings
"""

import os
os.environ.setdefault("HYDRA_FULL_ERROR", "1")  # Show full Hydra stack traces on error

import hydra

from src.experiments.registry import EXPERIMENTS

@hydra.main(config_path="config", config_name="default", version_base=None)
def main(cfg):
    """Look up the experiment type from the config and run it."""
    if cfg.exp_type not in EXPERIMENTS:
        raise ValueError(f"exp_type {cfg.exp_type} not implemented")

    # Each experiment constructor takes the full Hydra config and returns
    # a callable object (BaseExperiment subclass) that orchestrates
    # training, evaluation, and plotting.
    constructor = EXPERIMENTS[cfg.exp_type]
    exp = constructor(cfg)
    exp()  # Calls __call__ which runs the full pipeline

if __name__ == "__main__":
    main()
