"""
Binary classifier for evaluating generative model quality.

This module trains a neural network to discriminate between real (true)
and generated (fake) particle physics events. The key idea is that a
perfect generator would be indistinguishable from real data, yielding
AUC = 0.5. Deviations from 0.5 quantify how well the classifier can
tell real from fake, exposing deficiencies in the generator.

The classifier operates on three input representations:
  1. Per-particle features (pt, eta, phi, mass) -- already standardized
  2. Pairwise delta-R distances between all particle pairs
  3. Virtual (composite) particle features for intermediate resonances

Evaluation produces:
  - ROC curve (FPR vs TPR) and AUC score
  - Classification accuracy
  - Calibration curve (reliability diagram)
  - Likelihood ratio weights p_true/p_fake for reweighting plots
"""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import sigmoid

import glob
import os, time
from src.utils.logger import LOGGER, get_component_logger
from src.utils.momenta import delta_r_fast_pt as delta_r_fast, ensure_angle_pt as ensure_angle
from src.utils.coordinates import BaseCoordinates, COORDINATES

from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score
from sklearn.calibration import calibration_curve


class MLPClassifier(nn.Module):
    """MLP-based binary classifier for real vs. generated event discrimination.

    Wraps an MLP network with data preprocessing, training loop, early stopping,
    evaluation metrics (AUC, ROC, calibration), and likelihood-ratio reweighting.

    The classifier takes three input types:
      - events_proc: standardized per-particle features (batch, n_particles, n_features)
      - dr: pairwise delta-R distances (batch, n_pairs), a physics-informed feature
      - virtual: features of composite (virtual) particles from intermediate resonances

    All three are flattened and concatenated before being fed to the MLP.

    Args:
        net: The underlying MLP network (nn.Module).
        cfg_training: Training hyperparameters (lr, epochs, early stopping, etc.).
        cfg_preprocessing: Preprocessing feature flags (delta-R, virtual, 3-momentum).
        experiment: The experiment object providing data, coordinates, config access.
        device: Torch device to run on.
        angles_to_trigonometry: If True, expand angular features to (sin, cos).
        proc_name: Optional name for checkpoint file naming.
    """

    def __init__(
        self,
        net,
        cfg_training,
        cfg_preprocessing,
        experiment,
        device,
        angles_to_trigonometry: bool = False,
        proc_name: str | None = None,
        proc_idx: int | None = None,
    ):
        super().__init__()

        self.net = net.to(device)

        self.cfg_training = cfg_training
        self.cfg_preprocessing = cfg_preprocessing
        self.exp = experiment  # back-reference for data / coordinates / config access
        self.device = device
        self.proc_name = proc_name
        self.proc_idx = proc_idx
        # Per-process plotting metadata (virtual_components / _names /
        # _ranges). Pulled from the dataset rather than the experiment
        # so multi-process runs don't step on each other's state.
        self.plotting_config = (
            experiment.data.datasets[proc_idx].plotting_config
            if proc_idx is not None
            else None
        )

        self.coordinates: BaseCoordinates = self.exp.coordinates
        self.angles_to_trigonometry = angles_to_trigonometry

        # Hand-engineered feature flags. add_delta_r appends pairwise ΔR;
        # add_virtual appends composite-particle features; use_3_momentum
        # drops the redundant log m² channel for on-shell-particle slots.
        self.add_delta_r = bool(cfg_preprocessing.add_delta_r)
        self.add_virtual = bool(cfg_preprocessing.add_virtual)
        self.use_3_momentum = bool(cfg_preprocessing.use_3_momentum)

        # Virtual particles use a dedicated coord (default LogPxLogPyLogPzLogM2)
        # for wide-dynamic-range support, mirroring the plotter's choice.
        if self.add_virtual and self.plotting_config is not None:
            self._virtual_coords: BaseCoordinates | None = (
                COORDINATES[self.plotting_config.virtual_coords]()
            )
        else:
            self._virtual_coords = None

        # Per-(particle, post-trig-feature) keep mask used by use_3_momentum:
        # drop the last (log m²) feature for slots whose on-shell mass is set.
        if proc_idx is not None:
            ds = experiment.data.datasets[proc_idx]
            n_part = ds.n_momenta
            feat_pre = 4
            feat_post = feat_pre + (
                self.coordinates.num_angles if angles_to_trigonometry else 0
            )
            mask = torch.ones((n_part, feat_post), dtype=torch.bool)
            if self.use_3_momentum:
                on_shell = ds.on_shell_masses or [None] * n_part
                for i, m in enumerate(on_shell):
                    if m is not None and m >= 0:
                        mask[i, -1] = False  # log m² is the last feature
            self._on_shell_mask = mask
        else:
            self._on_shell_mask = None

        # Per-process classifier logger; falls back to the main LOGGER when no
        # process name is supplied (e.g. unit-test contexts).
        self._log = (
            get_component_logger("classifier", proc_name) if proc_name else LOGGER
        )

        num_parameters = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        self._log.info(f"Instantiated MLPClassifier with {num_parameters} learnable parameters")

    def get_data(self, events: torch.FloatTensor, events_proc: torch.FloatTensor, ijet:int, cls_params, eps=1e-10, dtype=torch.float32) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Prepare classifier inputs from raw and preprocessed events.

        Computes up to three feature groups, gated by ``cfg_preprocessing``:
          1. events_proc: already-standardized particle features (always)
          2. dr: pairwise ΔR distances, physics-locked to PtPhiEtaM
             (only when ``add_delta_r``)
          3. virtual: composite-particle features, in the dataset's
             ``virtual_coords`` (only when ``add_virtual`` and the
             dataset declares any virtual_components)

        Disabled feature groups return zero-width tensors with the right
        rank, so the dataloader / augmentation / forward path can stay
        shape-agnostic.

        The cls_params dict stores running mean/std for dr and virtual.
        On the first call (None values), statistics are computed from the
        data and stored for reuse on subsequent calls (e.g. fake data).

        Args:
            events: Raw four-momenta, shape (N, n_particles, 4).
            events_proc: Standardized features, shape (N, n_particles, n_features).
            ijet: Index into the data means/stds arrays for denormalization.
            cls_params: Dict holding normalization stats (populated in-place).

        Returns:
            Tuple of (events_proc, dr, virtual) tensors, plus updated cls_params.
        """
        events = events.cpu()
        events_proc = events_proc.cpu()
        B = events_proc.shape[0]

        assert torch.isfinite(events_proc).all()

        # Denormalize: undo (x - mean) / std to get raw coordinates
        mean = self.exp.data.means[ijet].to(device=events_proc.device)
        std = self.exp.data.stds[ijet].to(device=events_proc.device)
        naive_raw = events_proc * std + mean
        assert torch.isfinite(naive_raw).all()

        # ---- delta-R block (gated) ----------------------------------
        if self.add_delta_r:
            # Round-trip through PtPhiEtaM so ΔR is correct for any main
            # coord. delta_r_fast hardcodes phi=index 1, eta=index 2.
            fourm = self.coordinates.x_to_fourmomenta(naive_raw.numpy())
            ptphietam = COORDINATES["PtPhiEtaM"]().fourmomenta_to_x(fourm)
            ptphietam = torch.from_numpy(ptphietam)
            dr = delta_r_fast(ptphietam[..., None, :], ptphietam[..., None, :, :])
            rows, cols = torch.triu_indices(dr.shape[-1], dr.shape[-1], offset=1)
            dr = dr[:, rows, cols]
            assert torch.isfinite(dr).all()

            if cls_params["mean_dr"] is None or cls_params["std_dr"] is None:
                cls_params["std_dr"], cls_params["mean_dr"] = torch.std_mean(dr, dim=0)
                cls_params["std_dr"][cls_params["std_dr"] < 1e-3] = 1.0
            dr = (dr - cls_params["mean_dr"].to(device=dr.device)) / cls_params["std_dr"].to(device=dr.device)
        else:
            dr = events_proc.new_zeros(B, 0)

        # ---- virtual block (gated) ----------------------------------
        vc = (
            self.plotting_config.virtual_components
            if self.plotting_config is not None
            else []
        )
        if self.add_virtual and len(vc) > 0:
            assert self._virtual_coords is not None
            virtual = []
            for idx in vc:
                # Sum four-momenta of the constituent particles
                v = events[..., idx, :].sum(dim=-2)
                virtual.append(v)
            virtual = torch.stack(virtual, dim=-2)
            virtual = torch.from_numpy(
                self._virtual_coords.fourmomenta_to_x(virtual.numpy())
            )
            assert torch.isfinite(virtual).all()

            if cls_params["mean_virtual"] is None or cls_params["std_virtual"] is None:
                cls_params["std_virtual"], cls_params["mean_virtual"] = torch.std_mean(virtual, dim=0)
                cls_params["std_virtual"][cls_params["std_virtual"] < 1e-3] = 1.0
                # Skip standardisation of angular features (their distribution
                # is rotationally uniform, so std/mean are ill-defined).
                for ang_idx in self._virtual_coords.angle_indices:
                    cls_params["std_virtual"][:, ang_idx] = 1.
            virtual = (virtual - cls_params["mean_virtual"].to(device=virtual.device)) / cls_params["std_virtual"].to(device=virtual.device)
        else:
            # Zero-width virtual block. Use 4 as the inner dim (matches all
            # registered virtual coords) so consumers see a consistent rank.
            virtual = events_proc.new_zeros(B, 0, 4)

        events_proc = events_proc.to(dtype=dtype)
        dr = dr.to(dtype=dtype)
        virtual = virtual.to(dtype=dtype)

        assert torch.isfinite(events_proc).all()
        assert torch.isfinite(dr).all()
        assert torch.isfinite(virtual).all()
        return (events_proc, dr, virtual), cls_params
    
    def get_augmentation_collate_fn(self, rotation=False, unsorting=False):
        """Build a collate function that applies data augmentation.

        Two augmentations are supported:
          - rotation: Random phi rotation (azimuthal symmetry of the detector).
            Applied uniformly to all particles and virtual particles.
          - unsorting: Random permutation of particles within hard and soft
            groups separately, to test and enforce permutation invariance.
            The delta-R matrix is permuted consistently.
        """
        n_hard = self.exp.n_hard_particles

        def collate_fn(examples):
            events_proc = torch.stack([ex[0] for ex in examples], dim=0)
            dr = torch.stack([ex[1] for ex in examples], dim=0)
            virtual = torch.stack([ex[2] for ex in examples], dim=0)
            B = events_proc.shape[0]
            
            # Get actual number of particles from this batch
            num_particles = events_proc.shape[1]

            if unsorting:
                # Compute pair lookup dynamically for this batch's particle count
                rows, cols = torch.triu_indices(num_particles, num_particles, offset=1)
                pair_lookup = torch.full((num_particles, num_particles), -1, dtype=torch.long)
                pair_ids = torch.arange(rows.numel())
                pair_lookup[rows, cols] = pair_ids
                pair_lookup[cols, rows] = pair_ids
                soft_size = num_particles - n_hard
                perm_indices = torch.argsort(torch.rand(B, n_hard), dim=1)
                if soft_size > 0:
                    perm_indices_soft = torch.argsort(torch.rand(B, soft_size), dim=1)
                batch_idx = torch.arange(B).unsqueeze(1)

                # Permute particle features (hard and soft separately)
                events_proc[:, :n_hard] = events_proc[:, :n_hard][batch_idx, perm_indices]
                if soft_size > 0:
                    events_proc[:, n_hard:] = events_proc[:, n_hard:][batch_idx, perm_indices_soft]

                # Permute dr using the combined permutation (hard then soft)
                if dr.numel() > 0:
                    if soft_size > 0:
                        full_indices = torch.cat([perm_indices, perm_indices_soft + n_hard], dim=1)
                    else:
                        full_indices = perm_indices
                    gather_idx = pair_lookup[full_indices[:, rows], full_indices[:, cols]]
                    dr = dr.gather(1, gather_idx)

            if rotation:
                delta_phi = 2. * torch.pi * torch.rand(B, 1, 1)
                events_proc[..., 1:2] = ensure_angle(events_proc[..., 1:2] + delta_phi)
                # Virtual rotation is only meaningful when the virtual coord
                # has a periodic angle component. For non-angular coords
                # (e.g. LogPxLogPyLogPzLogM2) we'd need a fourmomenta
                # round-trip, which is out of scope; skip instead.
                if (
                    self.add_virtual
                    and self._virtual_coords is not None
                    and self._virtual_coords.num_angles > 0
                    and virtual.numel() > 0
                ):
                    ang_idx = self._virtual_coords.angle_indices[0]
                    virtual[..., ang_idx:ang_idx+1] = ensure_angle(
                        virtual[..., ang_idx:ang_idx+1] + delta_phi
                    )

            return (events_proc, dr, virtual)
        
        return collate_fn

    def _proc_name_str(self) -> str:
        return self.proc_name if self.proc_name else f"run{getattr(self.exp.cfg, 'run_idx', 0)}"

    def _tmp_ckpt_path(self, epoch: int) -> str:
        tmp_dir = os.path.join(self.exp.cfg.run_dir, "models", "classifier", "tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        return os.path.join(tmp_dir, f"{self._proc_name_str()}_epoch{epoch}.pt")

    def _final_ckpt_path(self) -> str:
        ckpt_dir = os.path.join(self.exp.cfg.run_dir, "models", "classifier")
        os.makedirs(ckpt_dir, exist_ok=True)
        return os.path.join(ckpt_dir, f"{self._proc_name_str()}_best.pt")

    def init_training(self):
        """Set up optimizer, learning rate scheduler, and likelihood ratio function."""
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg_training.lr)

        if self.cfg_training.scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                factor=self.cfg_training.lr_factor,
                patience=self.cfg_training.lr_patience,
            )
        else:
            self.scheduler = None

        # Likelihood ratio: for a sigmoid classifier with logit s,
        # p(true)/p(fake) = exp(s). Used for reweighting generated events.
        self.get_LR = lambda x: torch.exp(x)

    def train_test_val_split(self, data: torch.Tensor):
        splits = np.round(
            np.cumsum(self.cfg_training.train_test_val) * data.shape[0]
        ).astype("int")
        trn = data[:splits[0]]
        tst = data[splits[0]:splits[1]]
        val = data[splits[1]:]
        return {"trn": trn, "tst": tst, "val": val}

    def init_dataloader(self, data_true: torch.FloatTensor, data_fake: torch.FloatTensor):
        self._log.info(f"Classifier training data true/fake has {data_true['trn'][0].shape[0]:,} / {data_fake['trn'][0].shape[0]:,} entries")

        def create_dataloader(x, shuffle, drop_last, rotation=False, unsorting=False):
            return torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(*x),
                batch_size=self.cfg_training.batchsize,
                shuffle=shuffle,
                collate_fn=self.get_augmentation_collate_fn(rotation=rotation, unsorting=unsorting) if (rotation or unsorting) else None,
                drop_last=drop_last,
                num_workers=0,
                pin_memory=False
            )
        
        # Augmentation config: unsorting only for true data (fake data already learned invariance)
        cfg_rot = self.exp.cfg.dataloader.rotation
        cfg_unsort = self.exp.cfg.data.unsorting
        aug_config = {
            'trn': {'true': {'shuffle': True, 'drop_last': True, 'rotation': cfg_rot, 'unsorting': cfg_unsort},
                    'fake': {'shuffle': True, 'drop_last': True, 'rotation': cfg_rot, 'unsorting': False}},
            'val': {'true': {'shuffle': False, 'drop_last': False, 'rotation': False, 'unsorting': cfg_unsort},
                    'fake': {'shuffle': False, 'drop_last': False, 'rotation': False, 'unsorting': False}},
            'tst': {'true': {'shuffle': False, 'drop_last': False, 'rotation': False, 'unsorting': cfg_unsort},
                    'fake': {'shuffle': False, 'drop_last': False, 'rotation': False, 'unsorting': False}}
        }
        
        for split in ['trn', 'val', 'tst']:
            setattr(self, f'loaders_{split}', [
                create_dataloader(data_true[split], **aug_config[split]['true']),
                create_dataloader(data_fake[split], **aug_config[split]['fake'])
            ])

    @torch.set_grad_enabled(True)
    def train(self):
        self.init_training()
        self.tracker = {"loss": [], "val_loss": [], "lr": []}

        self._log.info(f"Starting to train classifier for {self.cfg_training.nepochs} epochs")
        t0 = time.time()
        smallest_val_loss, smallest_val_loss_epoch, es_patience = 1e10, 0, 0
        for epoch in range(self.cfg_training.nepochs):
            for batch_true, batch_fake in zip(*self.loaders_trn):
                self.training_step(batch_true, batch_fake)

            val_loss = self.validate()
            if self.cfg_training.scheduler == "ReduceLROnPlateau":
                self.scheduler.step(val_loss)
            if val_loss < smallest_val_loss:
                smallest_val_loss = val_loss
                smallest_val_loss_epoch = epoch
                es_patience = 0

                if self.cfg_training.es_load_best_model:
                    torch.save(self.net.state_dict(), self._tmp_ckpt_path(epoch))
            else:
                es_patience += 1
                if es_patience > self.cfg_training.es_patience:
                    self._log.info(f"Early stopping classifier in epoch {epoch}")
                    break

        dt = time.time() - t0
        self._log.info(f"Finished classifier training after {dt/60:.2f} min")
        if self.cfg_training.es_load_best_model:
            tmp_path = self._tmp_ckpt_path(smallest_val_loss_epoch)
            state_dict = torch.load(tmp_path, map_location=self.device)
            self._log.info(f"Loading best classifier from epoch {smallest_val_loss_epoch} ({tmp_path})")
            self.net.load_state_dict(state_dict)
            if self.exp.cfg.save:
                final_path = self._final_ckpt_path()
                torch.save(self.net.state_dict(), final_path)
                self._log.info(f"Saved classifier weights to {final_path}")
            # Clean up all tmp epoch checkpoints for this process
            tmp_dir = os.path.join(self.exp.cfg.run_dir, "models", "classifier", "tmp")
            for f in glob.glob(os.path.join(tmp_dir, f"{self._proc_name_str()}_epoch*.pt")):
                os.remove(f)

    def training_step(self, x_true, x_fake):
        self.net.train()
        loss = self.batch_loss(x_true, x_fake)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.tracker["loss"].append(loss.detach().cpu().item())
        self.tracker["lr"].append(self.optimizer.param_groups[0]["lr"])

    @torch.no_grad()
    def validate(self) -> torch.FloatTensor:
        self.net.eval()
        losses_true = []
        losses_fake = []
        for batch in self.loaders_val[0]:
            _events, _dr, _virtual = batch
            _events = _events.to(device=self.device)
            _dr = _dr.to(device=self.device)
            _virtual = _virtual.to(device=self.device)

            labels = torch.ones_like(_events[:, 0, [0]])
            logits = self(_events, _dr, _virtual)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
            losses_true.append(loss)
        for batch in self.loaders_val[1]:
            _events, _dr, _virtual = batch
            _events = _events.to(device=self.device)
            _dr = _dr.to(device=self.device)
            _virtual = _virtual.to(device=self.device)

            labels = torch.zeros_like(_events[:, 0, [0]])
            logits = self(_events, _dr, _virtual)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
            losses_fake.append(loss)

        losses_true = torch.cat(losses_true, dim=0).mean()
        losses_fake = torch.cat(losses_fake, dim=0).mean()

        val_loss = losses_true + losses_fake
        self.tracker["val_loss"].append(val_loss.cpu())
        return val_loss

    def batch_loss(
        self,
        x_true_batch: tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor],
        x_fake_batch: tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor],
    ) -> torch.FloatTensor:
        """Compute balanced BCE loss for a batch of true and fake events.

        True and fake batches may have different sizes. Per-sample weights
        (1/n_true for real, 1/n_fake for fake) ensure the two classes
        contribute equally to the loss regardless of batch size imbalance.
        """
        x_true_batch = (
            x_true_batch[0].to(self.device),
            x_true_batch[1].to(self.device),
            x_true_batch[2].to(self.device),
        )
        x_fake_batch = (x_fake_batch[0].to(self.device), x_fake_batch[1].to(self.device), x_fake_batch[2].to(self.device))
        # Concatenate true and fake along the batch dimension
        xs = (torch.cat((x_true_batch[0], x_fake_batch[0]), dim=0), torch.cat((x_true_batch[1], x_fake_batch[1]), dim=0), torch.cat((x_true_batch[2], x_fake_batch[2]), dim=0))
        n_true = x_true_batch[0].shape[0]
        n_fake = x_fake_batch[0].shape[0]
        # Balance weights so each class contributes equally to the total loss
        weights = torch.ones((xs[0].shape[0],1), dtype=xs[0].dtype, device=xs[0].device)
        weights[:n_true] = 1. / n_true
        weights[n_true:] = 1. / n_fake
        # Labels: 1 for true events, 0 for generated events
        labels = torch.cat((torch.ones_like(x_true_batch[0][:, 0, [0]]), torch.zeros_like(x_fake_batch[0][:, 0, [0]])), dim=0)
        logits = self(*xs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, weight=weights, reduction="sum")
        return loss
    
    def _build_features(
        self,
        events: torch.FloatTensor,
        dr: torch.FloatTensor,
        virtual: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Trig-expand, drop on-shell m² columns, and concatenate enabled groups.

        Single source of truth for the input layout shared by
        :class:`MLPClassifier.forward` and
        :class:`BDTClassifier._flatten_batch`. Honors ``angles_to_trigonometry``,
        ``use_3_momentum``, ``add_delta_r``, ``add_virtual``.
        """
        if self.angles_to_trigonometry:
            events = self.coordinates.angles_to_trigonometry_pt(events)
            if (
                self.add_virtual
                and self._virtual_coords is not None
                and self._virtual_coords.num_angles > 0
            ):
                virtual = self._virtual_coords.angles_to_trigonometry_pt(virtual)

        events_flat = events.reshape(events.shape[0], -1)
        if self.use_3_momentum and self._on_shell_mask is not None:
            mask = self._on_shell_mask.to(events_flat.device).reshape(-1)
            events_flat = events_flat[..., mask]

        parts = [events_flat]
        if self.add_delta_r:
            parts.append(dr.reshape(dr.shape[0], -1))
        if self.add_virtual:
            parts.append(virtual.reshape(virtual.shape[0], -1))
        return torch.cat(parts, dim=-1)

    def forward(self, events: torch.FloatTensor, dr: torch.FloatTensor, virtual: torch.FloatTensor) -> torch.FloatTensor:
        """Forward pass: build features and classify.

        Returns raw logits (not probabilities). Apply sigmoid to get p(true).
        """
        return self.net(self._build_features(events, dr, virtual))

    @torch.inference_mode()
    def evaluate(self):
        """Evaluate the trained classifier on the held-out test set.

        Computes and stores in self.results:
          - ROC curve (fpr, tpr) and AUC: measures discriminative power.
            AUC = 0.5 means the classifier cannot distinguish real from fake
            (ideal generator). AUC near 1.0 means easy to tell apart.
          - Accuracy: fraction of correctly classified events at threshold 0.5.
          - Calibration curve: how well predicted probabilities match true rates.
          - Likelihood ratio weights: exp(logit) = p(true)/p(fake), useful for
            reweighting generated distributions to match the true distribution.
          - Per-class scores, logits (probabilities), and weights.

        Also computes self.weights_fake: clamped likelihood ratios for the
        fake test set, used for reweighted histogram comparisons.
        """
        self.net.eval()
        scores_true, scores_fake = [], []
        for batch in self.loaders_tst[0]:
            _events, _dr, _virtual = batch
            _events = _events.to(device=self.device)
            _dr = _dr.to(device=self.device)
            _virtual = _virtual.to(device=self.device)
            scores_true.append(self(_events, _dr, _virtual))
        for batch in self.loaders_tst[1]:
            _events, _dr, _virtual = batch
            _events = _events.to(device=self.device)
            _dr = _dr.to(device=self.device)
            _virtual = _virtual.to(device=self.device)
            scores_fake.append(self(_events, _dr, _virtual))
        scores_true = torch.cat(scores_true, dim=0).squeeze().cpu()
        scores_fake = torch.cat(scores_fake, dim=0).squeeze().cpu()
        labels = torch.cat((torch.ones_like(scores_true), torch.zeros_like(scores_fake)), dim=0)
        scores = torch.cat((scores_true, scores_fake), dim=0)  # raw network output
        logits = sigmoid(scores)  # probabilities
        weights = self.get_LR(scores)  # likelihood ratio p_true/p_fake

        # extract metrics
        fpr, tpr, th = roc_curve(labels, logits)
        auc = roc_auc_score(labels, logits)
        accuracy = accuracy_score(labels, torch.round(logits))
        n_min = min(scores_true.shape[0], scores_fake.shape[0])
        labels_calib = torch.cat(
            (
                torch.ones_like(scores_true)[:n_min],
                torch.zeros_like(scores_fake)[:n_min],
            )
        )
        logits_calib = torch.cat(
            (sigmoid(scores_true)[:n_min], sigmoid(scores_fake)[:n_min])
        )
        prob_true, prob_pred = calibration_curve(labels_calib, logits_calib, n_bins=30)
        self._log.info(f"Classifier score: AUC={auc:.4f}, accuracy={accuracy:.4f}")
        self.results = {
            "labels": {
                "all": labels,
                "true": torch.ones_like(scores_true),
                "fake": torch.zeros_like(scores_fake),
            },
            "scores": {"all": scores, "true": scores_true, "fake": scores_fake},
            "logits": {
                "all": logits,
                "true": sigmoid(scores_true),
                "fake": sigmoid(scores_fake),
            },
            "weights": {
                "all": weights,
                "true": self.get_LR(scores_true),
                "fake": self.get_LR(scores_fake),
            },
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc,
            "accuracy": accuracy,
            "prob_true": prob_true,
            "prob_pred": prob_pred,
        }

        # evaluate weights on test sets (only fake) for reweighting plots
        scores_fake = []

        def unshuffle_dataloader(loader):
            return torch.utils.data.DataLoader(
                loader.dataset,
                batch_size=self.cfg_training.batchsize,
                shuffle=False,
                collate_fn=loader.collate_fn,  # preserve the collate (unsorting augmentation) for consistent evaluation
                num_workers=0,
                pin_memory=False,
            )
        
        for loader in [self.loaders_tst[1]]:
            for batch in unshuffle_dataloader(loader):
                _events, _dr, _virtual = batch
                _events = _events.to(device=self.device)
                _dr = _dr.to(device=self.device)
                _virtual = _virtual.to(device=self.device)
                scores_fake.append(self(_events, _dr, _virtual))
        scores_fake = torch.cat(scores_fake, dim=0).squeeze().cpu()
        self.weights_fake = self.get_LR(scores_fake).clamp(max=100)  # likelihood ratio p_true/p_fake

    def cleanup(self):
        """Free heavy resources while keeping results/tracker for plotting."""
        # Kill dataloader workers
        for attr in ["loaders_trn", "loaders_val", "loaders_tst"]:
            if hasattr(self, attr):
                delattr(self, attr)
        # Free network and optimizer
        if hasattr(self, "net"):
            self.net.cpu()
            del self.net
        for attr in ["optimizer", "scheduler"]:
            if hasattr(self, attr):
                delattr(self, attr)


class BDTClassifier(MLPClassifier):
    """BDT-based binary classifier (fast alternative to MLPClassifier).

    Uses a gradient-boosted decision tree — by default sklearn's
    :class:`HistGradientBoostingClassifier` — to discriminate truth from
    generated events. Matches the :class:`MLPClassifier` interface
    (``train``, ``evaluate``, ``results``, ``weights_fake``, ``tracker``,
    ``get_data``, ``train_test_val_split``, ``init_dataloader``, ``cleanup``)
    so it can be swapped in via the Hydra config without changes to
    ``evaluation.py`` or the plotter.

    The ``backend`` parameter selects the underlying BDT library:
      * ``"sklearn"`` (default) — ``HistGradientBoostingClassifier``
      * ``"xgboost"`` — ``xgboost.XGBClassifier`` (if installed)

    All data preparation (delta-R features, virtual particles, train/val/test
    split, feature standardisation) is inherited from :class:`MLPClassifier`.
    The BDT is trained on the concatenated and flattened feature tensor.
    """

    def __init__(
        self,
        cfg_training,
        cfg_preprocessing,
        experiment,
        device,
        angles_to_trigonometry: bool = False,
        proc_name: str | None = None,
        proc_idx: int | None = None,
        backend: str = "sklearn",
        **bdt_kwargs,
    ):
        # Bypass ``nn.Module.__init__`` via a tiny identity net so the parent
        # initialiser still runs (it only needs ``net.to(device)`` to succeed
        # and an empty ``.parameters()`` iterator).
        net = nn.Identity()
        super().__init__(
            net=net,
            cfg_training=cfg_training,
            cfg_preprocessing=cfg_preprocessing,
            experiment=experiment,
            device=device,
            angles_to_trigonometry=angles_to_trigonometry,
            proc_name=proc_name,
            proc_idx=proc_idx,
        )
        self.backend = str(backend).lower()
        self.bdt_kwargs = dict(bdt_kwargs)
        self.bdt = None

        self._log.info(
            f"Instantiated BDTClassifier (backend={self.backend}) "
            f"with extra kwargs: {self.bdt_kwargs}"
        )

    def _flatten_batch(self, events, dr, virtual):
        """Flatten (events, dr, virtual) into a single 2D feature matrix."""
        return self._build_features(events, dr, virtual).cpu().numpy()

    def _loader_to_numpy(self, loader):
        """Iterate a (non-shuffled) DataLoader and stack into numpy arrays."""
        xs = []
        for batch in loader:
            ev, dr, virt = batch
            xs.append(self._flatten_batch(ev, dr, virt))
        return np.concatenate(xs, axis=0) if xs else np.zeros((0, 0))

    def _build_bdt(self):
        if self.backend == "xgboost":
            try:
                from xgboost import XGBClassifier as XGB
            except ImportError as exc:
                raise RuntimeError(
                    "BDTClassifier backend='xgboost' requested but the xgboost "
                    f"package is not installed: {exc}. pip install xgboost, or "
                    "use backend='sklearn'."
                )
            defaults = dict(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                n_jobs=-1,
                eval_metric="logloss",
            )
            defaults.update(self.bdt_kwargs)
            return XGB(**defaults)
        if self.backend == "sklearn":
            from sklearn.ensemble import HistGradientBoostingClassifier
            defaults = dict(
                max_iter=200,
                max_depth=None,
                learning_rate=0.1,
                l2_regularization=0.0,
                early_stopping=True,
                validation_fraction=None,
                n_iter_no_change=10,
            )
            defaults.update(self.bdt_kwargs)
            return HistGradientBoostingClassifier(**defaults)
        raise ValueError(
            f"Unknown BDTClassifier backend '{self.backend}'. "
            "Use 'sklearn' or 'xgboost'."
        )

    def init_training(self):
        # BDTs have no incremental optimizer; just set up the tracker so the
        # plotter's loss-curve path runs without error.
        self.tracker = {"loss": [], "val_loss": [], "lr": []}
        # Likelihood ratio: BDTs output probabilities directly, so p_true/p_fake
        # is just the probability ratio (no exp). ``get_LR`` is still called on
        # logit-space scores that ``_to_logit`` converts to log(p/(1-p)).
        self.get_LR = lambda s: torch.exp(s)

    @staticmethod
    def _to_logit(p, eps=1e-7):
        """Convert probability p = P(true) to its logit (score in R)."""
        p = p.clamp(min=eps, max=1 - eps) if torch.is_tensor(p) else np.clip(p, eps, 1 - eps)
        if torch.is_tensor(p):
            return torch.log(p / (1 - p))
        return np.log(p / (1 - p))

    def train(self):
        self.init_training()

        # Gather training data from the dataloaders (no shuffle so data/label
        # pairing is deterministic; BDT will shuffle internally via subsample).
        def _concat(loader):
            xs = []
            for batch in loader:
                ev, dr, virt = batch
                xs.append(self._flatten_batch(ev, dr, virt))
            return np.concatenate(xs, axis=0) if xs else np.zeros((0, 0))

        x_true = _concat(self.loaders_trn[0])
        x_fake = _concat(self.loaders_trn[1])
        x_val_true = _concat(self.loaders_val[0])
        x_val_fake = _concat(self.loaders_val[1])

        X = np.concatenate((x_true, x_fake), axis=0)
        y = np.concatenate(
            (np.ones(x_true.shape[0]), np.zeros(x_fake.shape[0])), axis=0
        ).astype(np.int32)

        X_val = np.concatenate((x_val_true, x_val_fake), axis=0)
        y_val = np.concatenate(
            (np.ones(x_val_true.shape[0]), np.zeros(x_val_fake.shape[0])), axis=0
        ).astype(np.int32)

        # Balance classes via sample_weight (mirrors MLPClassifier.batch_loss)
        n_true, n_fake = x_true.shape[0], x_fake.shape[0]
        sample_weight = np.empty(X.shape[0], dtype=np.float64)
        sample_weight[:n_true] = 1.0 / max(n_true, 1)
        sample_weight[n_true:] = 1.0 / max(n_fake, 1)

        self._log.info(
            f"Training BDTClassifier on {X.shape[0]:,} events × {X.shape[1]} features "
            f"(true={n_true:,}, fake={n_fake:,})"
        )
        t0 = time.time()
        self.bdt = self._build_bdt()
        try:
            if self.backend == "xgboost":
                self.bdt.fit(
                    X, y,
                    sample_weight=sample_weight,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
            else:
                self.bdt.fit(X, y, sample_weight=sample_weight)
        except Exception as exc:
            self._log.warning(
                f"BDT fit failed with sample_weight ({exc}); retrying unweighted."
            )
            self.bdt = self._build_bdt()
            self.bdt.fit(X, y)
        dt = time.time() - t0
        self._log.info(f"Finished BDTClassifier training after {dt/60:.2f} min")

        # Record the final train/val log-loss so plotting has something to show.
        from sklearn.metrics import log_loss
        try:
            p_train = self.bdt.predict_proba(X)[:, 1]
            p_val = self.bdt.predict_proba(X_val)[:, 1]
            self.tracker["loss"].append(float(log_loss(y, p_train, sample_weight=sample_weight)))
            self.tracker["val_loss"].append(float(log_loss(y_val, p_val)))
            self.tracker["lr"].append(0.0)
        except Exception:
            pass

        if self.exp.cfg.save:
            import pickle
            final_path = self._final_ckpt_path().replace(".pt", ".pkl")
            with open(final_path, "wb") as f:
                pickle.dump(self.bdt, f)
            self._log.info(f"Saved BDT classifier to {final_path}")

    @torch.inference_mode()
    def evaluate(self):
        if self.bdt is None:
            raise RuntimeError("BDTClassifier.evaluate called before train()")

        X_true = self._loader_to_numpy(self.loaders_tst[0])
        X_fake = self._loader_to_numpy(self.loaders_tst[1])

        p_true = self.bdt.predict_proba(X_true)[:, 1]
        p_fake = self.bdt.predict_proba(X_fake)[:, 1]

        # Convert to logits so the downstream plotting code (which expects
        # scores in R and sigmoid(score) = probability) behaves identically
        # to the MLP case.
        scores_true = torch.from_numpy(self._to_logit(p_true)).float()
        scores_fake = torch.from_numpy(self._to_logit(p_fake)).float()
        labels = torch.cat(
            (torch.ones_like(scores_true), torch.zeros_like(scores_fake)), dim=0
        )
        scores = torch.cat((scores_true, scores_fake), dim=0)
        logits = sigmoid(scores)
        weights = self.get_LR(scores)

        fpr, tpr, th = roc_curve(labels.numpy(), logits.numpy())
        auc = roc_auc_score(labels.numpy(), logits.numpy())
        accuracy = accuracy_score(labels.numpy(), torch.round(logits).numpy())
        n_min = min(scores_true.shape[0], scores_fake.shape[0])
        labels_calib = torch.cat(
            (torch.ones_like(scores_true)[:n_min], torch.zeros_like(scores_fake)[:n_min])
        )
        logits_calib = torch.cat(
            (sigmoid(scores_true)[:n_min], sigmoid(scores_fake)[:n_min])
        )
        prob_true, prob_pred = calibration_curve(
            labels_calib.numpy(), logits_calib.numpy(), n_bins=30
        )
        self._log.info(f"BDT classifier score: AUC={auc:.4f}, accuracy={accuracy:.4f}")

        self.results = {
            "labels": {
                "all": labels,
                "true": torch.ones_like(scores_true),
                "fake": torch.zeros_like(scores_fake),
            },
            "scores": {"all": scores, "true": scores_true, "fake": scores_fake},
            "logits": {
                "all": logits,
                "true": sigmoid(scores_true),
                "fake": sigmoid(scores_fake),
            },
            "weights": {
                "all": weights,
                "true": self.get_LR(scores_true),
                "fake": self.get_LR(scores_fake),
            },
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc,
            "accuracy": accuracy,
            "prob_true": prob_true,
            "prob_pred": prob_pred,
        }

        # Per-event reweighting weights (capped to avoid tail blow-up).
        self.weights_fake = self.get_LR(scores_fake).clamp(max=100)

    def cleanup(self):
        super().cleanup()
        if hasattr(self, "bdt"):
            self.bdt = None
