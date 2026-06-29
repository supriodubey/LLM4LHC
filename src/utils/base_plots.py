"""
Base-level plotting utilities for training curves.

Provides two simple functions used throughout the evaluation pipeline:

* :func:`plot_loss` -- plots training and validation loss curves (and
  optionally the learning rate schedule) as a function of iteration.
  Useful for diagnosing convergence, overfitting, or learning-rate issues.
* :func:`plot_metric` -- generic metric-vs-iteration plot (e.g. gradient
  norm over training).

Both functions write directly to a ``PdfPages`` file handle so that
multiple plots can be collected into a single PDF.

Matplotlib is configured to use the Bitstream Charter serif font with
LaTeX rendering for publication-quality figures.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

# --- Matplotlib global style ---
# plt.rcParams["font.family"] = "serif"
# plt.rcParams["font.serif"] = "Charter"
plt.rcParams["text.usetex"] = False  # some nodes lack dvipng/LaTeX; disable usetex for portability
plt.rcParams[
    "text.latex.preamble"
] = r"\usepackage[bitstream-charter]{mathdesign} \usepackage{amsmath} \usepackage{siunitx}"

FONTSIZE = 14
FONTSIZE_LEGEND = 13
FONTSIZE_TICK = 12


def to_cpu_list(data):
    """Move CUDA tensors to CPU scalars so matplotlib can handle them."""
    return [x.cpu().item() if isinstance(x, torch.Tensor) else x for x in data]


def plot_loss(file, losses, lr=None, labels=None, logy=True, top_quant=1.0):
    """Plot one or more loss curves vs. iteration, optionally with the LR schedule.

    Parameters
    ----------
    file : PdfPages
        Open PDF handle to write the figure into.
    losses : list[list[float]]
        Each inner list is one loss curve (e.g. [train_loss, val_loss]).
    lr : list[float] or None
        Learning rate at each iteration.  Plotted on a secondary y-axis.
    labels : list[str] or None
        Legend labels for each loss curve.
    logy : bool
        If True, use a logarithmic y-axis (helpful for losses that span
        several orders of magnitude).
    top_quant : float
        If < 1, clip the y-axis to this quantile of the combined losses.
        Useful for ignoring early-training spikes.
    """
    losses = [to_cpu_list(loss) for loss in losses]
    lr = to_cpu_list(lr) if lr is not None else None

    # Drop trailing empty curves (e.g. no validation history yet). Only run
    # the second-curve check when there actually is a second curve, so this
    # helper is safe to call with a single-element ``losses`` list (used by
    # the per-process val MSE plots).
    if len(losses) > 1 and len(losses[1]) == 0:
        losses = [losses[0]]
        if labels is not None:
            labels = [labels[0]]
    labels = [None for _ in range(len(losses))] if labels is None else labels

    # Anchor the x-axis on the true training-step count. ``lr`` is appended
    # once per optimizer step, so ``len(lr)`` equals the step count. Falling
    # back to the densest loss curve lets callers that pass ``lr=None`` still
    # share a coherent axis.
    N_total = len(lr) if lr is not None else max(len(l) for l in losses)

    fig, ax = plt.subplots()
    for i, loss, label in zip(range(len(losses)), losses, labels):
        if len(loss) == N_total:
            its = range(1, N_total + 1)
        else:
            # Sparse curve (e.g. val_loss recorded once per epoch, or a
            # per-process MSE): stretch its K samples across 1..N_total so
            # x = training step, matching the lr axis.
            its = np.linspace(N_total / len(loss), N_total, len(loss))
        ax.plot(its, loss, label=label)

    if logy:
        ax.set_yscale("log")
    if lr is not None:
        # Show the learning rate on a secondary y-axis, anchored on its own
        # (dense) step index so "step N" sits at the same x as every loss
        # curve.
        axright = ax.twinx()
        axright.plot(range(1, len(lr) + 1), lr,
                     label="learning rate", color="crimson")
        axright.set_ylabel("Learning rate", fontsize=FONTSIZE)

    if top_quant < 1.:
        # Clip the y-axis to ignore outlier loss spikes at early iterations.
        # Concatenate over however many curves are present (handles the
        # single-curve case used by per-process val MSE plots).
        flat = np.concatenate([np.asarray(loss).flatten() for loss in losses])
        top_loss = np.quantile(flat, top_quant)
        ax.set_ylim(top=top_loss)

    ax.set_xlabel("Number of iterations", fontsize=FONTSIZE)
    ax.set_ylabel("Loss", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE_LEGEND, frameon=False, loc="upper right")
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close()


def plot_metric(file, metrics, metric_label, labels=None, logy=False):
    """Plot a generic scalar metric (e.g. gradient norm) vs. iteration.

    Parameters
    ----------
    file : PdfPages
        Open PDF handle.
    metrics : list[list[float]]
        Each inner list is one metric curve.
    metric_label : str
        Y-axis label describing what is being plotted.
    labels : list[str] or None
        Legend labels.
    logy : bool
        Logarithmic y-axis.
    """
    metrics = [to_cpu_list(metric) for metric in metrics]

    labels = [None for _ in range(len(metrics))] if labels is None else labels
    iterations = range(1, len(metrics[0]) + 1)
    fig, ax = plt.subplots()
    for i, metric, label in zip(range(len(metrics)), metrics, labels):
        if len(metric) == len(iterations):
            its = iterations
        else:
            frac = len(metrics[0]) / len(metric)
            its = np.arange(1, len(metric) + 1) * frac
        ax.plot(its, metric, label=label)

    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(metric_label, fontsize=FONTSIZE)
    ax.set_xlabel("Number of iterations", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE_LEGEND, frameon=False, loc="upper left")
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close()
