"""
Network utility functions and shared constants.

Provides a registry of activation function classes used across all
network modules (MLP, Transformer, CFM head). Activation is selected
by name string in config files and resolved here at construction time.
"""

import torch

# Registry mapping activation name strings to PyTorch module classes.
# Used by MLP, Transformer, and other modules for config-driven activation selection.
ACTIVATION_CLASSES = {
    "gelu": torch.nn.GELU,
    "relu": torch.nn.ReLU,
    "silu": torch.nn.SiLU
}
