"""
Experiment registry for the JetLLM framework.

This module serves as the central import point for discovering all available
experiment types.  It works by:

    1. Importing every module listed in ``_EXPERIMENT_MODULES``.
    2. Each of those modules uses the ``@register_experiment("name")`` decorator
       (defined in ``experiment.py``) to register its experiment class into the
       global ``EXPERIMENTS`` dict.
    3. Downstream code (e.g. the Hydra entry point) imports ``EXPERIMENTS`` from
       here and looks up the requested experiment by name.

To add a new experiment type, create a subclass of ``BaseExperiment`` with the
``@register_experiment`` decorator and add its module path to
``_EXPERIMENT_MODULES`` below.
"""

from importlib import import_module

from src.experiments.experiment import EXPERIMENTS

# List of modules containing experiment classes.  Importing each module triggers
# its @register_experiment decorator, populating the EXPERIMENTS dict.
_EXPERIMENT_MODULES = (
    "src.experiments.partonlevel.experiment",
    "src.experiments.amplitude.experiment",
)

for module_name in _EXPERIMENT_MODULES:
    import_module(module_name)

__all__ = ["EXPERIMENTS"]
