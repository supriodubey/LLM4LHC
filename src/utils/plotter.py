"""
High-level plotting orchestration for JetLLM evaluation.

This module contains the top-level ``plot_*`` functions that the evaluation
pipeline calls after training and generation.  Each function:

1. Iterates over physics processes (e.g. ttbar, Z+jets).
2. Extracts the relevant observable from the Train / Test / Generated
   datasets.
3. Calls the low-level histogram or curve drawing routines from
   :mod:`src.utils.plots` and :mod:`src.utils.base_plots`.
4. Optionally overlays classifier-reweighted or masked distributions
   for a more stringent validation of the generator.

Plot categories
---------------
* **Losses** (:func:`plot_losses`) -- training/validation loss curves and
  gradient norms.
* **Classifier** (:func:`plot_classifier`) -- classifier score
  distributions, ROC curves, calibration plots, and weight histograms.
  The binary classifier tries to tell real from generated events; AUC ~ 0.5
  means the generator is faithful.
* **Four-momenta** (:func:`plot_fourmomenta`) -- per-particle (E, px, py,
  pz) distributions.
* **Observables** (:func:`plot_observables`) -- per-particle (pT, phi, eta,
  mass) distributions in the physically intuitive detector coordinates.
* **Preprocessed** (:func:`plot_preprocessed`) -- distributions in the
  CFM latent (preprocessed) space, i.e. whatever coordinate system was
  chosen for generation after the forward transform and normalization
  (e.g. log pT, phi, eta, log m^2 for LogPtPhiEtaLogM2). Axes are
  z-scored.
* **Delta** (:func:`plot_delta`) -- pairwise angular separations
  (Delta-eta, Delta-phi, Delta-R) between particles.
* **Virtual plots** -- five mirrored categories for reconstructed virtual
  (composite) particles, summing daughter four-momenta before rendering:
  :func:`plot_virtual_fourmomenta` (E, px, py, pz),
  :func:`plot_virtual_observables` ((pT, φ, η, m), hosts the mass zoom),
  :func:`plot_virtual_preprocessed` (chosen coord from
  ``plotting_config.virtual_coords``), :func:`plot_virtual_delta`
  (pairwise Δη/Δφ/ΔR between virtuals, ≥2 virtuals),
  :func:`plot_virtual_deta_dphi` (2D Δη/Δφ between virtuals).
* **2D correlations** (:func:`plot_deta_dphi`) -- Delta-eta vs. Delta-phi
  scatter plots.
"""

import numpy as np
import math
from matplotlib.backends.backend_pdf import PdfPages
import torch

from src.utils.momenta import (
    delta_eta_pt,
    delta_phi_pt,
    delta_r_pt,
    fourmomenta_to_PtPhiEtaM_pt,
)
from src.utils.coordinates import COORDINATES
from src.utils.base_plots import plot_loss, plot_metric
from src.utils.plots import (
    plot_histogram,
    plot_histogram_2d,
    plot_calibration,
    simple_histogram,
    plot_roc,
)


def _auto_range(data: torch.Tensor, coord_idx: int, is_fourmomenta: bool = False) -> list:
    """Compute a data-driven histogram range from test data.

    Uses quantiles to avoid extreme outliers distorting the plot range.

    coord_idx 0: E / pT    -> [0, Q99]           (always non-negative)
    coord_idx 1: px         -> symmetric Q99.5    (fourmomenta)
                 phi        -> [-pi, pi]          (jet coords)
    coord_idx 2: py / eta   -> symmetric Q99.5
    coord_idx 3: pz         -> [Q0.5, Q99.5]     (fourmomenta)
                 mass       -> [0, Q99]           (jet coords)
    """
    if data.shape[0] == 0:
        return [0.0, 1.0]
    arr = data.numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
    if coord_idx == 0:
        return [0.0, float(np.quantile(arr, 0.99))]
    elif coord_idx == 1:
        if is_fourmomenta:
            bound = max(abs(float(np.quantile(arr, 0.005))), abs(float(np.quantile(arr, 0.995))))
            return [-bound, bound]
        else:
            return [-np.pi, np.pi]
    elif coord_idx == 2:
        bound = max(abs(float(np.quantile(arr, 0.005))), abs(float(np.quantile(arr, 0.995))))
        return [-bound, bound]
    else:  # coord_idx == 3
        if is_fourmomenta:
            return [float(np.quantile(arr, 0.005)), float(np.quantile(arr, 0.995))]
        else:
            return [0.0, float(np.quantile(arr, 0.99))]


def apply_unsorting_augmentation(data, exp):
    """Randomly permute particle ordering within each event.

    In many physics processes the particles have a canonical ordering (e.g.
    by pT).  To test whether the model has correctly learned the physics
    rather than the ordering convention, we randomly shuffle the particle
    order before comparing distributions.  Hard (prompt) and soft (jet)
    particles are shuffled independently.
    """

    n_hard = exp.n_hard_particles

    B, P = data.shape[:2]

    # Unsorting augmentation for the first n_hard particles
    perm_indices = torch.argsort(torch.rand(B, n_hard, device=data.device), dim=1)
    data[:, :n_hard] = data[
        torch.arange(B, device=data.device).unsqueeze(1), perm_indices
    ]

    # Optionally unsort the remaining soft/jet particles
    n_soft = P - n_hard
    if n_soft > 0:
        perm_indices_soft = torch.argsort(
            torch.rand(B, n_soft, device=data.device), dim=1
        )
        data[:, n_hard:] = data[
            torch.arange(B, device=data.device).unsqueeze(1), n_hard + perm_indices_soft
        ]

    return data


def plot_losses(exp, filename, model_label, unsorting):
    """Plot training and validation loss curves, plus gradient norms.

    Produces two loss plots (linear and clipped y-axis) and one gradient
    norm plot.  Additionally, per-process validation MSE is plotted if
    available.
    """
    if exp.train_loss is None:
        return

    with PdfPages(filename) as file:
        plot_loss(
            file,
            [exp.train_loss, exp.val_loss],
            exp.train_lr,
            labels=["train loss", "val loss"],
            logy=True,
        )
        plot_loss(
            file,
            [exp.train_loss, exp.val_loss],
            exp.train_lr,
            labels=["train loss", "val loss"],
            logy=True,
            top_quant=0.9,
        )
        plot_metric(
            file,
            [exp.train_grad_norm],
            "Gradient norm",
            logy=True,
        )

        val_metrics = exp.val_metrics or {}
        for proc in exp.cfg.data.procs:
            mse = val_metrics.get(f"{proc}.mse")
            if not mse:
                continue
            plot_loss(
                file,
                [mse],
                lr=exp.train_lr,
                labels=[f"val mse {proc}"],
                logy=True,
            )


def plot_classifier(exp, filename, model_label, unsorting, proc_ids=None):
    """Plot all classifier diagnostics: loss, scores, weights, ROC, calibration.

    A binary classifier is trained to distinguish real from generated events.
    If the generator is perfect the classifier should achieve AUC ~ 0.5 (no
    better than random).  The classifier weights (likelihood ratios) can also
    be used to reweight generated events.
    """
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            # classifier train and validation loss
            plot_loss(
                file,
                [exp.classifiers[iproc].tracker[key] for key in ["loss", "val_loss"]],
                lr=exp.classifiers[iproc].tracker["lr"],
                labels=[f"train BCE {proc}", f"val BCE {proc}"],
                logy=True,
            )

            # probabilities
            data = [
                exp.classifiers[iproc].results["logits"]["true"],
                exp.classifiers[iproc].results["logits"]["fake"],
            ]
            simple_histogram(
                file,
                data,
                labels=["Test", "Generator"],
                xrange=[0, 1],
                xlabel="Classifier score",
                logx=False,
                logy=False,
            )
            simple_histogram(
                file,
                data,
                labels=["Test", "Generator"],
                xrange=[0, 1],
                xlabel="Classifier score",
                logx=False,
                logy=True,
            )

            # weights
            data = [
                exp.classifiers[iproc].results["weights"]["true"],
                exp.classifiers[iproc].results["weights"]["fake"],
            ]
            simple_histogram(
                file,
                data,
                labels=["Test", "Generator"],
                xrange=[0, 5],
                xlabel="Classifier weights",
                logx=False,
                logy=False,
            )
            simple_histogram(
                file,
                data,
                labels=["Test", "Generator"],
                xrange=[1e-3, 1e2],
                xlabel="Classifier weights",
                logx=True,
                logy=True,
            )

            # roc curve
            plot_roc(
                file,
                exp.classifiers[iproc].results["tpr"],
                exp.classifiers[iproc].results["fpr"],
                exp.classifiers[iproc].results["auc"],
            )
            # calibration curve
            plot_calibration(
                file,
                exp.classifiers[iproc].results["prob_true"],
                exp.classifiers[iproc].results["prob_pred"],
            )


def plot_fourmomenta(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Plot per-particle Cartesian 4-momentum distributions (E, px, py, pz).

    For each particle and each of the four components, a 1D histogram
    comparing Train, Test, and Generated events is produced.  Optionally,
    classifier-reweighted or masked distributions are overlaid.
    """
    obs_names = []
    for name in exp.obs_names_index:
        obs_names.extend(
            [
                "E_{" + name + "}",
                "p_{x," + name + "}",
                "p_{y," + name + "}",
                "p_{z," + name + "}",
            ]
        )

    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            # Apply unsorting augmentation to all datasets if configured
            if unsorting:
                data_trn = apply_unsorting_augmentation(exp.data.raw["trn"][iproc], exp)
                data_tst = apply_unsorting_augmentation(exp.data.raw["tst"][iproc], exp)
                data_gen = exp.data.raw["gen"][iproc]
            else:
                data_trn = exp.data.raw["trn"][iproc]
                data_tst = exp.data.raw["tst"][iproc]
                data_gen = exp.data.raw["gen"][iproc]
            num_components = 4 * (exp.data.datasets[iproc].n_momenta)
            for channel in range(num_components):

                def extract(event):
                    event = event.clone()
                    event = event.to(device="cpu", dtype=torch.float64)
                    if event.shape[0] == 0:
                        return event.new_empty(0)
                    event = event.reshape(event.shape[0], num_components)[:, channel]
                    return event

                train = extract(data_trn)
                test = extract(data_tst)
                model = extract(data_gen)

                xlabel = rf"{obs_names[channel]}~[\mathrm{{GeV}}]"

                if exp.cfg.plotting.get("auto_ranges", False):
                    xrange = _auto_range(test, channel % 4, is_fourmomenta=True)
                else:
                    xrange = exp.fourmomentum_ranges[channel % 4]
                logy = False

                # Whole Test and Generated dataset
                plot_histogram(
                    file=file,
                    train=train,
                    test=test,
                    model=model,
                    title=exp.plot_titles[iproc],
                    xlabel=xlabel,
                    xrange=xrange,
                    logy=logy,
                    model_label=model_label,
                )
                if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                    # Reweight or Mask on Classifier Test Set only
                    split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                    split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                    events_true_test = extract(split_tst["tst"])
                    events_true_train = extract(split_tst["trn"])
                    events_fake_test = extract(split_gen["tst"])
                    xlabel = rf"{obs_names[channel]}~[\mathrm{{GeV}}]"

                    plot_histogram(
                        file=file,
                        train=events_true_train,
                        test=events_true_test,
                        model=events_fake_test,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=logy,
                        model_label=model_label,
                        weights=weights[proc_id],
                        mask_dict=mask_dict[proc_id],
                    )


def plot_observables(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Plot per-particle jet observables (pT, phi, eta, mass).

    These are the physically intuitive cylindrical detector coordinates.
    pT and mass are plotted with log y-axis (they span orders of magnitude),
    while phi and eta are plotted with linear y-axis.
    """
    obs_names = []
    for name in exp.obs_names_index:
        obs_names.extend(
            [
                "p_{T," + name + "}",
                r"\phi_{" + name + "}",
                r"\eta_{" + name + "}",
                "m_{" + name + "}",
            ]
        )
    logys = [True, False, False, False]

    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            if unsorting:
                data_trn = apply_unsorting_augmentation(
                    exp.data.raw["trn"][iproc].clone(), exp
                )
                data_tst = apply_unsorting_augmentation(
                    exp.data.raw["tst"][iproc].clone(), exp
                )
                data_gen = exp.data.raw["gen"][iproc]
            else:
                data_trn = exp.data.raw["trn"][iproc]
                data_tst = exp.data.raw["tst"][iproc]
                data_gen = exp.data.raw["gen"][iproc]
            # Apply unsorting augmentation to all datasets if configured
            num_components = 4 * (
                exp.data.datasets[iproc].n_momenta
            )
            for channel in range(num_components):

                def extract(event):
                    event = event.clone()
                    event = event.to(device="cpu", dtype=torch.float64)
                    if event.shape[0] == 0:
                        return event.new_empty(0)
                    event = fourmomenta_to_PtPhiEtaM_pt(event)
                    event = event.reshape(event.shape[0], num_components)[:, channel]
                    return event

                train = extract(data_trn)
                test = extract(data_tst)
                model = extract(data_gen)

                if any(
                    obs_names[channel].startswith(prefix) for prefix in ["p_{T,", "m_{"]
                ):
                    xlabel = rf"{obs_names[channel]}~[\mathrm{{GeV}}]"
                else:
                    xlabel = obs_names[channel]
                if exp.cfg.plotting.get("auto_ranges", False):
                    xrange = _auto_range(test, channel % 4, is_fourmomenta=False)
                else:
                    xrange = exp.jetmomentum_ranges[channel % 4]
                logy = logys[channel % 4]
                # Whole Test and Generated dataset
                plot_histogram(
                    file=file,
                    train=train,
                    test=test,
                    model=model,
                    title=exp.plot_titles[iproc],
                    xlabel=xlabel,
                    xrange=xrange,
                    logy=logy,
                    model_label=model_label,
                )
                if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                    # Reweight or Mask on Classifier Test Set only
                    split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                    split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                    events_true_test = extract(split_tst["tst"])
                    events_true_train = extract(split_tst["trn"])
                    events_fake_test = extract(split_gen["tst"])
                    if any(
                        obs_names[channel].startswith(prefix)
                        for prefix in ["p_{T,", "m_{"]
                    ):
                        xlabel = rf"{obs_names[channel]}~[\mathrm{{GeV}}]"
                    else:
                        xlabel = obs_names[channel]
                    plot_histogram(
                        file=file,
                        train=events_true_train,
                        test=events_true_test,
                        model=events_fake_test,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=logy,
                        model_label=model_label,
                        weights=weights[proc_id],
                        mask_dict=mask_dict[proc_id],
                    )


def plot_preprocessed(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Plot distributions in the CFM latent (preprocessed) space.

    Shows the data in whatever coordinate system was chosen for
    generation, after the forward coord transform and normalisation.
    The non-angular components should roughly follow a standard normal
    distribution when the preprocessing pipeline is correct and the
    generator produces well-behaved outputs.
    """
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            # Apply unsorting augmentation to all datasets if configured
            if unsorting:
                data_trn = apply_unsorting_augmentation(
                    exp.data.prepd["trn"][iproc].clone(), exp
                )
                data_tst = apply_unsorting_augmentation(
                    exp.data.prepd["tst"][iproc].clone(), exp
                )
                data_gen = exp.data.prepd["gen"][iproc]
            else:
                data_trn = exp.data.prepd["trn"][iproc]
                data_tst = exp.data.prepd["tst"][iproc]
                data_gen = exp.data.prepd["gen"][iproc]

            num_components = math.prod(data_trn.shape[1:])
            coord_names = exp.coordinates.component_names
            n_particles = exp.data.datasets[iproc].n_momenta
            obs_names = exp.data.datasets[iproc].plotting_config.obs_names_index if (
                exp.data.datasets[iproc].plotting_config is not None
            ) else [f"p{i+1}" for i in range(n_particles)]
            if coord_names:
                prepd_names = [
                    c.format(p) for p in obs_names for c in coord_names
                ]
            else:
                prepd_names = [str(i) for i in range(num_components)]

            def extract(x, channel):
                x = x.clone()
                x = x.to(device="cpu", dtype=torch.float64)
                if x.shape[0] == 0:
                    return x.new_empty(0)
                x = x.reshape(x.shape[0], num_components)
                x = x[:, channel]
                return x

            num_channels = data_gen.reshape(data_gen.shape[0], -1).shape[1] if data_trn.shape[0] == 0 else num_components
            for channel in range(num_channels):
                train = extract(data_trn, channel)
                test = extract(data_tst, channel)
                model = extract(data_gen, channel)
                xlabel = prepd_names[channel] if channel < len(prepd_names) else str(channel)
                xrange = [-5, 5]
                logy = False
                # Whole Test and Generated dataset
                plot_histogram(
                    file=file,
                    train=train,
                    test=test,
                    model=model,
                    title=exp.plot_titles[iproc],
                    xlabel=xlabel,
                    xrange=xrange,
                    logy=logy,
                    model_label=model_label,
                )
                if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                    split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                    split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                    events_true_train = extract(split_tst["trn"], channel)
                    events_true_test = extract(split_tst["tst"], channel)
                    events_fake_test = extract(split_gen["tst"], channel)
                    plot_histogram(
                        file=file,
                        train=events_true_train,
                        test=events_true_test,
                        model=events_fake_test,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=logy,
                        model_label=model_label,
                        weights=weights[proc_id],
                        mask_dict=mask_dict[proc_id],
                    )


def plot_delta(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Plot pairwise angular separations: Delta-eta, Delta-phi, Delta-R.

    For every unique pair of particles, three histograms are produced:
    - Delta-eta: pseudorapidity difference (sensitive to longitudinal
      correlations).
    - Delta-phi: azimuthal angle difference (sensitive to back-to-back
      topology).
    - Delta-R = sqrt(Delta-eta^2 + Delta-phi^2): the standard angular
      distance in collider physics, crucial for jet clustering.

    These observables test whether the generator correctly captures
    inter-particle correlations, not just single-particle distributions.
    """
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            # Apply unsorting augmentation to all datasets if configured
            if unsorting:
                data_trn = apply_unsorting_augmentation(exp.data.raw["trn"][iproc], exp)
                data_tst = apply_unsorting_augmentation(exp.data.raw["tst"][iproc], exp)
                data_gen = exp.data.raw["gen"][iproc]
            else:
                data_trn = exp.data.raw["trn"][iproc]
                data_tst = exp.data.raw["tst"][iproc]
                data_gen = exp.data.raw["gen"][iproc]
            num_particles = exp.data.datasets[iproc].n_momenta
            particles = np.arange(num_particles)

            for idx1 in particles:
                for idx2 in particles:
                    if idx1 >= idx2:
                        continue

                    # delta eta
                    get_delta_eta = lambda x: delta_eta_pt(
                        fourmomenta_to_PtPhiEtaM_pt(x), idx1, idx2
                    )
                    xlabel = (
                        r"\Delta \eta_{%s}"
                        % f"{exp.obs_names_index[idx1]},{exp.obs_names_index[idx2]}"
                    )
                    xrange = [-6.0, 6.0]
                    train = get_delta_eta(data_trn).to(
                        device="cpu", dtype=torch.float64
                    )
                    test = get_delta_eta(data_tst).to(device="cpu", dtype=torch.float64)
                    model = get_delta_eta(data_gen).to(
                        device="cpu", dtype=torch.float64
                    )
                    # Whole Test and Generated dataset
                    plot_histogram(
                        file=file,
                        train=train,
                        test=test,
                        model=model,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=False,
                        model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(
                            data_tst
                        )
                        split_gen = exp.classifiers[iproc].train_test_val_split(
                            data_gen
                        )
                        events_true_train = get_delta_eta(split_tst["trn"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_true_test = get_delta_eta(split_tst["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_fake_test = get_delta_eta(split_gen["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        plot_histogram(
                            file=file,
                            train=events_true_train,
                            test=events_true_test,
                            model=events_fake_test,
                            title=exp.plot_titles[iproc],
                            xlabel=xlabel,
                            xrange=xrange,
                            logy=False,
                            model_label=model_label,
                            weights=weights[proc_id],
                            mask_dict=mask_dict[proc_id],
                        )

                    # delta phi
                    # get_delta_phi = lambda x: delta_phi_pt(fourmomenta_to_PtPhiEtaM_pt(x / exp.units), idx1, idx2)
                    get_delta_phi = lambda x: delta_phi_pt(
                        fourmomenta_to_PtPhiEtaM_pt(x), idx1, idx2
                    )
                    xlabel = (
                        r"\Delta \phi_{%s}"
                        % f"{exp.obs_names_index[idx1]},{exp.obs_names_index[idx2]}"
                    )
                    xrange = [-math.pi, math.pi]
                    train = get_delta_phi(data_trn).to(
                        device="cpu", dtype=torch.float64
                    )
                    test = get_delta_phi(data_tst).to(device="cpu", dtype=torch.float64)
                    model = get_delta_phi(data_gen).to(
                        device="cpu", dtype=torch.float64
                    )
                    plot_histogram(
                        file=file,
                        train=train,
                        test=test,
                        model=model,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=False,
                        model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(
                            data_tst
                        )
                        split_gen = exp.classifiers[iproc].train_test_val_split(
                            data_gen
                        )
                        events_true_train = get_delta_phi(split_tst["trn"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_true_test = get_delta_phi(split_tst["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_fake_test = get_delta_phi(split_gen["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        plot_histogram(
                            file=file,
                            train=events_true_train,
                            test=events_true_test,
                            model=events_fake_test,
                            title=exp.plot_titles[iproc],
                            xlabel=xlabel,
                            xrange=xrange,
                            logy=False,
                            model_label=model_label,
                            weights=weights[proc_id],
                            mask_dict=mask_dict[proc_id],
                        )

                    # delta R
                    # get_delta_r = lambda x: delta_r_pt(fourmomenta_to_PtPhiEtaM_pt(x / exp.units), idx1, idx2)
                    get_delta_r = lambda x: delta_r_pt(
                        fourmomenta_to_PtPhiEtaM_pt(x), idx1, idx2
                    )
                    xlabel = (
                        r"\Delta R_{%s}"
                        % f"{exp.obs_names_index[idx1]},{exp.obs_names_index[idx2]}"
                    )
                    xrange = [0.0, 8.0]
                    train = get_delta_r(data_trn).to(device="cpu", dtype=torch.float64)
                    test = get_delta_r(data_tst).to(device="cpu", dtype=torch.float64)
                    model = get_delta_r(data_gen).to(device="cpu", dtype=torch.float64)
                    plot_histogram(
                        file=file,
                        train=train,
                        test=test,
                        model=model,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        xrange=xrange,
                        logy=False,
                        model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(
                            data_tst
                        )
                        split_gen = exp.classifiers[iproc].train_test_val_split(
                            data_gen
                        )
                        events_true_train = get_delta_r(split_tst["trn"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_true_test = get_delta_r(split_tst["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        events_fake_test = get_delta_r(split_gen["tst"]).to(
                            device="cpu", dtype=torch.float64
                        )
                        plot_histogram(
                            file=file,
                            train=events_true_train,
                            test=events_true_test,
                            model=events_fake_test,
                            title=exp.plot_titles[iproc],
                            xlabel=xlabel,
                            xrange=xrange,
                            logy=False,
                            model_label=model_label,
                            weights=weights[proc_id],
                            mask_dict=mask_dict[proc_id],
                        )


def _iter_virtuals(exp, proc_id, unsorting):
    iproc = exp.data.proc_id_to_iproc(proc_id)
    """Yield (data_trn, data_tst, data_gen, components, stem, pc) per virtual.

    Shared setup for every plot_virtual_* function: handles unsorting and
    skips processes whose plotting_config has no virtuals.
    """
    if unsorting:
        data_trn = apply_unsorting_augmentation(exp.data.raw["trn"][iproc], exp)
        data_tst = apply_unsorting_augmentation(exp.data.raw["tst"][iproc], exp)
    else:
        data_trn = exp.data.raw["trn"][iproc]
        data_tst = exp.data.raw["tst"][iproc]
    data_gen = exp.data.raw["gen"][iproc]

    pc = exp.data.datasets[iproc].plotting_config
    vc = pc.virtual_components if pc is not None else []
    vn = pc.virtual_names if pc is not None else []
    for components, stem in zip(vc, vn):
        yield data_trn, data_tst, data_gen, components, stem, pc


def _virtual_fourmomenta(x, components):
    """Sum daughter fourmomenta into the parent's fourmomentum.

    The summed tensor has shape (N, 4) in (E, px, py, pz).
    """
    return x[..., components, :].sum(dim=-2)


def plot_virtual_fourmomenta(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Per-virtual Cartesian 4-momentum distributions (E, px, py, pz)."""
    component_templates = [r"E_{{{}}}", r"p_{{x,{}}}", r"p_{{y,{}}}", r"p_{{z,{}}}"]
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            for data_trn, data_tst, data_gen, components, stem, pc in _iter_virtuals(
                exp, proc_id, unsorting
            ):
                get_v = lambda x: _virtual_fourmomenta(x, components)
                train = get_v(data_trn).to(device="cpu", dtype=torch.float64) if data_trn.shape[0] > 0 else data_trn.new_empty(0, 4)
                test = get_v(data_tst).to(device="cpu", dtype=torch.float64) if data_tst.shape[0] > 0 else data_tst.new_empty(0, 4)
                model = get_v(data_gen).to(device="cpu", dtype=torch.float64)
                for j in range(4):
                    xlabel = rf"{component_templates[j].format(stem)}~[\mathrm{{GeV}}]"
                    xrange = _auto_range(test[:, j], j, is_fourmomenta=True)
                    plot_histogram(
                        file=file, train=train[:, j], test=test[:, j], model=model[:, j],
                        title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                        logy=False, model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                        split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                        ev_train = get_v(split_tst["trn"]).to(device="cpu", dtype=torch.float64)
                        ev_test = get_v(split_tst["tst"]).to(device="cpu", dtype=torch.float64)
                        ev_fake = get_v(split_gen["tst"]).to(device="cpu", dtype=torch.float64)
                        plot_histogram(
                            file=file, train=ev_train[:, j], test=ev_test[:, j], model=ev_fake[:, j],
                            title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                            logy=False, model_label=model_label,
                            weights=weights[proc_id], mask_dict=mask_dict[proc_id],
                        )


def plot_virtual_observables(
    exp, filename, model_label, unsorting, weights, mask_dict,
    zoom_mass=False, zoom_range=(85, 100), proc_ids=None,
):
    """Per-virtual physics observables (pT, phi, eta, m).

    Hosts the mass zoom (``zoom_mass=True``, ``zoom_range`` in GeV),
    which is always on a linear mass axis regardless of
    ``plotting_config.virtual_coords``.
    """
    component_templates = [r"p_{{T,{}}}", r"\phi_{{{}}}", r"\eta_{{{}}}", r"m_{{{}}}"]
    units = ["GeV", None, None, "GeV"]
    logys = [True, False, False, False]
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            for iv, (data_trn, data_tst, data_gen, components, stem, pc) in enumerate(
                _iter_virtuals(exp, proc_id, unsorting)
            ):
                vr = pc.virtual_ranges if pc is not None else None
                get_v = lambda x: fourmomenta_to_PtPhiEtaM_pt(_virtual_fourmomenta(x, components))
                train = get_v(data_trn).to(device="cpu", dtype=torch.float64) if data_trn.shape[0] > 0 else data_trn.new_empty(0, 4)
                test = get_v(data_tst).to(device="cpu", dtype=torch.float64) if data_tst.shape[0] > 0 else data_tst.new_empty(0, 4)
                model = get_v(data_gen).to(device="cpu", dtype=torch.float64)
                for j in range(4):
                    label = component_templates[j].format(stem)
                    xlabel = rf"{label}~[\mathrm{{{units[j]}}}]" if units[j] else label
                    if exp.cfg.plotting.get("auto_ranges", False) or vr is None:
                        xrange = _auto_range(test[:, j], j, is_fourmomenta=False)
                    else:
                        xrange = vr[4 * iv + j]
                    plot_histogram(
                        file=file, train=train[:, j], test=test[:, j], model=model[:, j],
                        title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                        logy=logys[j], model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                        split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                        ev_train = get_v(split_tst["trn"]).to(device="cpu", dtype=torch.float64)
                        ev_test = get_v(split_tst["tst"]).to(device="cpu", dtype=torch.float64)
                        ev_fake = get_v(split_gen["tst"]).to(device="cpu", dtype=torch.float64)
                        plot_histogram(
                            file=file, train=ev_train[:, j], test=ev_test[:, j], model=ev_fake[:, j],
                            title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                            logy=logys[j], model_label=model_label,
                            weights=weights[proc_id], mask_dict=mask_dict[proc_id],
                        )
                    # Mass zoom (always linear m, independent of virtual_coords)
                    if zoom_mass and j == 3:
                        plot_histogram(
                            file=file, train=train[:, j], test=test[:, j], model=model[:, j],
                            title=exp.plot_titles[iproc] + rf" (Zoom {zoom_range[0]}-{zoom_range[1]}~GeV)",
                            xlabel=xlabel, xrange=list(zoom_range),
                            logy=logys[j], model_label=model_label,
                        )
                        if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                            plot_histogram(
                                file=file, train=ev_train[:, j], test=ev_test[:, j], model=ev_fake[:, j],
                                title=exp.plot_titles[iproc] + rf" (Zoom {zoom_range[0]}-{zoom_range[1]}~GeV)",
                                xlabel=xlabel, xrange=list(zoom_range),
                                logy=logys[j], model_label=model_label,
                                weights=weights[proc_id], mask_dict=mask_dict[proc_id],
                            )


def plot_virtual_preprocessed(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Per-virtual distributions in ``plotting_config.virtual_coords``.

    Resolves the coord class from the global ``COORDINATES`` registry,
    applies its ``fourmomenta_to_x`` to each virtual's summed
    fourmomenta, and histograms every component. Axis labels come from
    the coord's ``component_names`` templates filled with the virtual's
    stem.
    """
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            for data_trn, data_tst, data_gen, components, stem, pc in _iter_virtuals(
                exp, proc_id, unsorting
            ):
                coord = COORDINATES[pc.virtual_coords]()
                component_names = coord.component_names or []

                def to_coord(x):
                    if x.shape[0] == 0:
                        d = len(component_names) if component_names else 4
                        return x.new_empty(0, d)
                    fm = _virtual_fourmomenta(x, components)
                    arr = coord.fourmomenta_to_x(fm.cpu().numpy())
                    return torch.from_numpy(arr)

                train = to_coord(data_trn).to(device="cpu", dtype=torch.float64)
                test = to_coord(data_tst).to(device="cpu", dtype=torch.float64)
                model = to_coord(data_gen).to(device="cpu", dtype=torch.float64)
                d = train.shape[1] if train.shape[0] > 0 else test.shape[1] if test.shape[0] > 0 else model.shape[1]
                for j in range(d):
                    template = component_names[j] if j < len(component_names) else "c_{{{},{}}}".format(j, "{}")
                    xlabel = template.format(stem)
                    xrange = _auto_range(test[:, j], min(j, 3), is_fourmomenta=False) if test.shape[0] > 0 else [-5, 5]
                    plot_histogram(
                        file=file, train=train[:, j], test=test[:, j], model=model[:, j],
                        title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                        logy=False, model_label=model_label,
                    )
                    if weights[proc_id] is not None or mask_dict[proc_id] is not None:
                        split_tst = exp.classifiers[iproc].train_test_val_split(data_tst)
                        split_gen = exp.classifiers[iproc].train_test_val_split(data_gen)
                        ev_train = to_coord(split_tst["trn"]).to(device="cpu", dtype=torch.float64)
                        ev_test = to_coord(split_tst["tst"]).to(device="cpu", dtype=torch.float64)
                        ev_fake = to_coord(split_gen["tst"]).to(device="cpu", dtype=torch.float64)
                        plot_histogram(
                            file=file, train=ev_train[:, j], test=ev_test[:, j], model=ev_fake[:, j],
                            title=exp.plot_titles[iproc], xlabel=xlabel, xrange=xrange,
                            logy=False, model_label=model_label,
                            weights=weights[proc_id], mask_dict=mask_dict[proc_id],
                        )


def _gather_virtual_PtPhiEtaM(exp, proc_id, unsorting):
    """Return lists of PtPhiEtaM-stacked virtuals for (train, test, gen) and stems.

    Output shape per split: (N_events, n_virtuals, 4). Used by the pairwise
    delta / deta_dphi plots which need every virtual materialised alongside
    every other.
    """
    stems = []
    train_list, test_list, gen_list = [], [], []
    for data_trn, data_tst, data_gen, components, stem, pc in _iter_virtuals(
        exp, proc_id, unsorting
    ):
        stems.append(stem)

        def get_v(x):
            if x.shape[0] == 0:
                return x.new_empty(0, 4)
            return fourmomenta_to_PtPhiEtaM_pt(_virtual_fourmomenta(x, components))

        train_list.append(get_v(data_trn))
        test_list.append(get_v(data_tst))
        gen_list.append(get_v(data_gen))

    if not stems:
        return None, None, None, []

    def stack(xs):
        nonempty = [x for x in xs if x.shape[0] > 0]
        if not nonempty:
            return xs[0].new_empty(0, len(xs), 4)
        # all nonempty tensors must agree on N
        return torch.stack(xs, dim=1)

    return stack(train_list), stack(test_list), stack(gen_list), stems


def plot_virtual_delta(exp, filename, model_label, unsorting, weights, mask_dict, proc_ids=None):
    """Pairwise (Δη, Δφ, ΔR) between reconstructed virtuals (PtPhiEtaM)."""
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            train, test, gen, stems = _gather_virtual_PtPhiEtaM(exp, proc_id, unsorting)
            if len(stems) < 2:
                continue
            for idx1 in range(len(stems)):
                for idx2 in range(idx1 + 1, len(stems)):
                    stem_pair = f"{stems[idx1]},{stems[idx2]}"
                    for getter, label, xrange, logy in (
                        (delta_eta_pt, rf"\Delta \eta_{{{stem_pair}}}", [-6.0, 6.0], False),
                        (delta_phi_pt, rf"\Delta \phi_{{{stem_pair}}}", [-np.pi, np.pi], False),
                        (delta_r_pt, rf"\Delta R_{{{stem_pair}}}", [0.0, 8.0], False),
                    ):
                        get_d = lambda x: getter(x, idx1, idx2)
                        tr_v = get_d(train).to(device="cpu", dtype=torch.float64) if train.shape[0] > 0 else train.new_empty(0)
                        te_v = get_d(test).to(device="cpu", dtype=torch.float64) if test.shape[0] > 0 else test.new_empty(0)
                        mo_v = get_d(gen).to(device="cpu", dtype=torch.float64) if gen.shape[0] > 0 else gen.new_empty(0)
                        plot_histogram(
                            file=file, train=tr_v, test=te_v, model=mo_v,
                            title=exp.plot_titles[iproc], xlabel=label, xrange=xrange,
                            logy=logy, model_label=model_label,
                        )


def plot_virtual_deta_dphi(exp, filename, model_label, unsorting, proc_ids=None):
    """2D (Δη, Δφ) scatter between reconstructed virtuals (PtPhiEtaM)."""
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            _, test, gen, stems = _gather_virtual_PtPhiEtaM(exp, proc_id, unsorting)
            if len(stems) < 2:
                continue
            for idx1 in range(len(stems)):
                for idx2 in range(idx1 + 1, len(stems)):
                    stem_pair = f"{stems[idx1]},{stems[idx2]}"

                    def construct(x):
                        deta = delta_eta_pt(x, idx1, idx2)
                        dphi = delta_phi_pt(x, idx1, idx2)
                        return torch.stack([deta, dphi], axis=-1).to(device="cpu", dtype=torch.float64)

                    te_v = construct(test) if test.shape[0] > 0 else test.new_empty(0, 2)
                    mo_v = construct(gen) if gen.shape[0] > 0 else gen.new_empty(0, 2)
                    plot_histogram_2d(
                        file=file, test=te_v, model=mo_v,
                        title=exp.plot_titles[iproc],
                        xlabel=rf"\Delta \eta_{{{stem_pair}}}",
                        ylabel=rf"\Delta \phi_{{{stem_pair}}}",
                        xrange=[-4.0, 4.0], yrange=[-np.pi, np.pi],
                        model_label=model_label,
                    )


def plot_deta_dphi(exp, filename, model_label, unsorting, proc_ids=None):
    """Plot 2D Delta-eta vs. Delta-phi scatter plots for each particle pair.

    These 2D correlations reveal angular structure (e.g. back-to-back
    topology, collinear emissions) that may be invisible in 1D marginals.
    Test and Generated distributions are shown side by side.
    """
    with PdfPages(filename) as file:
        for iproc, proc in enumerate(exp.cfg.data.procs):
            proc_id = int(exp.data.datasets[iproc].proc_id)
            if proc_ids is not None and proc_id not in proc_ids:
                continue
            num_particles = exp.data.datasets[iproc].n_momenta
            particles = np.arange(num_particles)

            for idx1 in particles:
                for idx2 in particles:
                    if idx1 >= idx2:
                        continue

                    def construct(event):
                        # event = event / exp.units
                        deta = delta_eta_pt(fourmomenta_to_PtPhiEtaM_pt(event), idx1, idx2)
                        dphi = delta_phi_pt(fourmomenta_to_PtPhiEtaM_pt(event), idx1, idx2)
                        res = torch.stack([deta, dphi], axis=-1)
                        res = res.to(device="cpu", dtype=torch.float64)
                        return res

                    if unsorting:
                        test = construct(
                            apply_unsorting_augmentation(
                                exp.data.raw["tst"][iproc].clone(), exp
                            )
                        )
                        model = construct(exp.data.raw["gen"][iproc])
                    else:
                        test = construct(exp.data.raw["tst"][iproc])
                        model = construct(exp.data.raw["gen"][iproc])
                    xlabel = (
                        r"\Delta \eta_{%s}"
                        % f"{exp.obs_names_index[idx1]},{exp.obs_names_index[idx2]}"
                    )
                    ylabel = (
                        r"\Delta \phi_{%s}"
                        % f"{exp.obs_names_index[idx1]},{exp.obs_names_index[idx2]}"
                    )
                    xrange = [-4.0, 4.0]
                    yrange = [-np.pi, np.pi]
                    plot_histogram_2d(
                        file=file,
                        test=test,
                        model=model,
                        title=exp.plot_titles[iproc],
                        xlabel=xlabel,
                        ylabel=ylabel,
                        xrange=xrange,
                        yrange=yrange,
                        model_label=model_label,
                    )
