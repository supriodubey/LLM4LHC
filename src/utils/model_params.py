"""
Utility for counting and logging model parameters.

Separates the count into *backbone* parameters and *head* parameters, which
is useful for monitoring how many parameters live in the LLM backbone vs. the
CFM prediction head.

The full parameter table is written to a *detail* logger (typically
``get_component_logger("model")``, which writes to ``logs/model.log``) so it
does not flood the main run log.  The function returns the per-bucket totals
so the caller can emit a one-line summary to the main logger.
"""


def count_model_params(detail_log, model, model_name) -> tuple[int, int, int]:
    """Write the full parameter table to *detail_log*; return totals.

    Parameters
    ----------
    detail_log : logging.Logger
        Logger that receives the verbose per-parameter table.
    model : torch.nn.Module
        The model whose parameters are inspected.
    model_name : str
        Human-readable name printed alongside the total count.

    Returns
    -------
    (total, backbone, head) : tuple[int, int, int]
        Total learnable parameter count, backbone-only count, head-only
        count.  Caller is expected to log a one-line summary to the
        main logger.
    """
    detail_log.info("==== Model parameters (name, shape) ====")
    num_parameters = 0
    head_params = 0
    model_params = 0

    for name, param in model.named_parameters():
        detail_log.info(f"{name} {tuple(param.shape)}")
        if param.requires_grad:
            param_count = param.numel()
            num_parameters += param_count
            # Separate head (CFM prediction layers) from backbone (LLM)
            if name.startswith("head."):
                head_params += param_count
            else:
                model_params += param_count

    detail_log.info("==== End of parameter list ====")
    detail_log.info(
        f"Instantiated model {model_name} with {num_parameters:,} learnable parameters"
    )
    detail_log.info(f"Model parameters (excluding head): {model_params:,}")
    detail_log.info(f"Head parameters: {head_params:,}")

    return num_parameters, model_params, head_params
