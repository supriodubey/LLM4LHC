"""LLM factory dispatch. Add new LLM backends here."""

from src.models.LLM.Qwen2.construct_model import get_llm as LLM_Qwen2
from src.models.LLM.Qwen3VL.construct_model import get_llm as LLM_Qwen3VL

# Default: Qwen2 (backwards compatible)
LLM = LLM_Qwen2

__all__ = ["LLM", "LLM_Qwen2", "LLM_Qwen3VL"]
