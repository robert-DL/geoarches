from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import diffusers
import pandas as pd
import torch
import torch.nn as nn
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from hydra.utils import instantiate
from tensordict import TensorDict
from tqdm import tqdm

from geoarches.backbones import dit
from geoarches.dataloaders import zarr
from geoarches.lightning_modules import BaseLightningModule
from geoarches.utils import variable_lead as vl
from geoarches.utils.batch_utils import advance_batch
from geoarches.utils.tensordict_utils import tensordict_apply, tensordict_cat


def create_var_masks(variables_to_mask, dataset_vars, levels):
    """Builds 0/1 masks that switch off the generative correction for some variables.

    Args:
        variables_to_mask: {"surface": [var, ...], "level": [var, ...] or {var: [level, ...]}}.
            A level variable given by name only, or as {var: all}, is masked at all levels.
        dataset_vars: {"surface": [...], "level": [...]}, the dataset's variable order.
        levels: the dataset's pressure levels.

    Returns:
        TensorDict with "surface" (n_surface, 1, 1, 1) and "level" (n_level, n_levels, 1, 1),
        shaped like the state scaler, 0 where masked and 1 elsewhere.
    """
    masked_surface = list(variables_to_mask.get("surface") or [])
    masked_level = variables_to_mask.get("level") or {}
    if not hasattr(masked_level, "items"):
        masked_level = {var: "all" for var in masked_level}
    masked_level = {
        var: list(levels) if lvls in (None, "all") else list(lvls)
        for var, lvls in masked_level.items()
    }

    unknown = [v for v in masked_surface if v not in dataset_vars["surface"]] + [
        v for v in masked_level if v not in dataset_vars["level"]
    ]
    unknown_levels = [
        (v, lvl) for v, lvls in masked_level.items() for lvl in lvls if lvl not in levels
    ]
    if unknown or unknown_levels:
        raise ValueError(f"mask_variables: unknown variables {unknown} or levels {unknown_levels}")

    surface = torch.tensor([v not in masked_surface for v in dataset_vars["surface"]]).float()
    level = torch.tensor(
        [[lvl not in masked_level.get(v, []) for lvl in levels] for v in dataset_vars["level"]]
    ).float()
    return TensorDict(surface=surface[:, None, None, None], level=level[:, :, None, None])


class DiffusionModule(BaseLightningModule):
    """
    this module is for learning the diffusion stuff
    """

    def __init__(
        self,
        cfg,
        stats_cfg,
        name="diffusion",
        cond_dim=32,
        # Temporary flag to allow backward compatibility with older checkpoints.
        cond_times_backward_compatible=False,
        cond_times=["month", "hour_of_day"],
        num_train_timesteps=1000,
        scheduler="flow",  # only available option
        prediction_type="sample",  # or velocity
        beta_schedule="squaredcos_cap_v2",
        beta_start=0.0001,
        beta_end=0.012,
        conditional="",  # things that the model is conditioned
        load_deterministic_model=False,
        pow=2,
        lr=1e-4,
        betas=(0.9, 0.98),
        weight_decay=1e-5,
        num_warmup_steps=1000,
        num_training_steps=300000,
        num_cycles=0.5,
        learn_residual=False,
        sd3_timestep_sampling=True,
        noise_scheduler=None,
        inference_scheduler=None,
        use_masked_loss=True,
        mask_variables: None | dict = None,
        lead_time_hours=24,
        variable_lead_hours: None | dict = None,
        lead_conditioning: bool | dict = False,
        **kwargs,
    ):
        """
        loss_delta_normalization: str, either delta or pred.
        lead_time_hours: base lead of the dataloader (lead of the variables not in
            variable_lead_hours). Only used with variable_lead_hours.
        variable_lead_hours: per-variable leads as in the Era5ForecastVariableLead
            dataloader ({name: hours or [candidate hours]}); set it from the dataloader
            config. Each variable's diffusion target is then scaled with the residual
            stats of its own prediction step, which needs a "{step}" template in
            compute_state_scaler_args.residual_stats_path.
        lead_conditioning: add a VariableLeadEmbedder of batch["variable_lead_hours"]
            to the conditioning. True, or a dict of VariableLeadEmbedder kwargs. Only
            informative if the leads are sampled (candidate lists).
        """
        super().__init__()
        self.__dict__.update(
            {k: v for k, v in locals().items() if k != "self" and not k.startswith("_")}
        )

        self.cfg = cfg
        self.backbone = instantiate(cfg.backbone)  # necessary to put it on device
        self.embedder = instantiate(cfg.embedder)

        stats = instantiate(stats_cfg.module)
        self.variables = stats.variables
        self.levels = stats.levels

        # Variables the generative model does not correct (their residual is 0, so
        # they come out as pred_state). Not a buffer, so checkpoints stay compatible.
        self.mask_variables = mask_variables
        self.var_mask = (
            create_var_masks(mask_variables, self.variables, self.levels)
            if mask_variables
            else None
        )

        # Per-variable leads (see geoarches.utils.variable_lead). Without
        # variable_lead_hours every variable has the base lead: the old behaviour.
        self.lead_candidates = vl.parse_variable_lead_hours(
            variable_lead_hours, self.variables, lead_time_hours
        )
        self.mixed_leads = vl.has_mixed_leads(self.lead_candidates, lead_time_hours)
        if self.mixed_leads:
            if learn_residual != "pred" or (
                stats_cfg.compute_state_scaler_args.state_normalization != "pred"
            ):
                raise ValueError(
                    "Per-variable leads need learn_residual='pred' and state_normalization='pred'."
                )
            if cfg.val.metrics_kwargs.rollout_iterations > 1:
                raise ValueError(
                    "Per-variable leads: validation can only score one step "
                    "(val.metrics_kwargs.rollout_iterations=1); advance_batch can't roll "
                    "out a state whose variables have different leads."
                )

        self.det_model = None
        if load_deterministic_model:
            # TODO: confirm that it works
            from geoarches.lightning_modules.base_module import AvgModule, load_module

            if isinstance(load_deterministic_model, str):
                self.det_model, _ = load_module(load_deterministic_model)
            else:
                # load averaging model
                self.det_model = AvgModule(load_deterministic_model)
            # det_model is a fixed pretrained ensemble only ever called under
            # sample_rollout's torch.set_grad_enabled(False) -- it produces no
            # gradients. Freeze it (removing its params from DDP's expected
            # gradient-sync set, which otherwise crashes with "unused
            # parameters") and keep it in eval mode permanently: Lightning
            # puts the whole LightningModule (submodules included) back into
            # train() at the start of every training epoch, which would
            # otherwise re-enable det_model's dropout/batchnorm each time.
            self.det_model.requires_grad_(False)
            self.det_model.eval()

        # cond_dim should be given as arg to the backbone
        # State time conditioning.
        self.cond_times_backward_compatible = cond_times_backward_compatible
        if cond_times_backward_compatible:
            self.month_embedder = dit.TimestepEmbedder(cond_dim)
            self.hour_embedder = dit.TimestepEmbedder(cond_dim)
        else:
            self.time_embedders = nn.ModuleDict(
                {time: dit.TimestepEmbedder(cond_dim) for time in cond_times}
            )
        # Noise level
        self.timestep_embedder = dit.TimestepEmbedder(cond_dim)
        # Per-variable lead time (zero-initialised output, see VariableLeadEmbedder).
        self.lead_embedder = None
        if lead_conditioning:
            self.lead_embedder = dit.VariableLeadEmbedder(
                n_vars=len(self.lead_candidates),
                hidden_size=cond_dim,
                **(dict(lead_conditioning) if isinstance(lead_conditioning, Mapping) else {}),
            )

        self.noise_scheduler = noise_scheduler or FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=num_train_timesteps
        )

        self.inference_scheduler = inference_scheduler or deepcopy(self.noise_scheduler)
        self._setup_state_scaler(stats, stats_cfg)
        self.loss_coeffs = stats.compute_loss_coeffs(**stats_cfg.compute_loss_coeffs_args)
        if stats_cfg.compute_loss_coeffs_args.get("normalize_zero_skill", False):
            f = stats.compute_zero_skill_scaler(
                self.state_scaler,
                stats_cfg.compute_loss_coeffs_args.loss_weight_per_variable,
                wms=self._residual_wms(stats),
            )
            self.loss_coeffs = tensordict_apply(torch.mul, self.loss_coeffs, f)
        self.state_normalization = stats_cfg.compute_state_scaler_args.state_normalization
        # self.target_mean = stats.get_target_mean()

        # set up metrics
        self.val_metrics = nn.ModuleList(
            [instantiate(metric, **cfg.val.metrics_kwargs) for metric in cfg.val.metrics]
        )
        self.test_metrics = nn.ModuleDict(
            {
                metric_name: instantiate(metric, **cfg.inference.metrics_kwargs)
                for metric_name, metric in cfg.inference.metrics.items()
            }
        )

        self.test_outputs = []
        self.validation_samples = {}

    def _setup_state_scaler(self, stats, stats_cfg):
        """Sets self.state_scaler and, for per-variable leads, self.scaler_bank.

        The diffusion target of variable v is (next - pred) * data_std / residual_std,
        where residual_std must be the residual stat of v's own prediction step (e.g.
        step05 for a 5-day SST). With leads sampled per sample the scaler differs per
        sample, so a bank (n_leads, n_vars, ...) is kept and indexed per batch in
        state_scaler_for().
        """
        scaler_args = dict(stats_cfg.compute_state_scaler_args)
        self.scaler_leads, self.scaler_bank = None, None
        if not self.mixed_leads:
            step = 1 if stats.has_residual_stats_template else None
            self.state_scaler = stats.compute_state_scaler(**scaler_args, step=step)
            return

        self.scaler_leads = sorted({lead for c in self.lead_candidates for lead in c})
        per_lead = {
            lead: stats.compute_state_scaler(**scaler_args, step=lead // self.lead_time_hours)
            for lead in self.scaler_leads
        }
        self.scaler_bank = TensorDict(
            {g: torch.stack([per_lead[lead][g] for lead in self.scaler_leads]) for g in vl.GROUPS},
            batch_size=[],
        )
        # For batches without variable_lead_hours (only valid with fixed leads).
        self.state_scaler = vl.select_per_variable(
            per_lead, vl.default_leads(self.lead_candidates), self.variables
        )

    def _residual_wms(self, stats):
        """Residual wms for zero-skill loss normalization, per variable at its own step."""
        if not self.mixed_leads:
            return stats.load_residual_wms(step=1) if stats.has_residual_stats_template else None
        if vl.has_random_leads(self.lead_candidates):
            raise NotImplementedError("Zero-skill loss normalization with sampled leads.")
        per_lead = {
            lead: TensorDict(
                dict(zip(vl.GROUPS, stats.load_residual_wms(step=lead // self.lead_time_hours))),
                batch_size=[],
            )
            for lead in self.scaler_leads
        }
        wms = vl.select_per_variable(
            per_lead, vl.default_leads(self.lead_candidates), self.variables
        )
        return wms["surface"], wms["level"]

    def batch_leads(self, batch):
        """(bs, n_vars) leads in hours: batch["variable_lead_hours"] or the fixed leads."""
        if "variable_lead_hours" in batch:
            return batch["variable_lead_hours"].to(self.device)
        if vl.has_random_leads(self.lead_candidates):
            raise ValueError(
                "Leads are sampled per sample, but the batch has no variable_lead_hours."
            )
        bs = batch["state"].shape[0]
        leads = torch.tensor(vl.default_leads(self.lead_candidates), device=self.device)
        return leads.expand(bs, -1)

    def state_scaler_for(self, batch):
        """Diffusion target scaler, per sample when the batch carries variable_lead_hours."""
        if self.scaler_bank is None or "variable_lead_hours" not in batch:
            return self.state_scaler.to(self.device)

        leads = batch["variable_lead_hours"].to(self.device)
        known = torch.tensor(self.scaler_leads, device=self.device)
        match = leads[..., None] == known  # (bs, n_vars, n_leads)
        if not match.any(-1).all():
            raise ValueError(
                f"Batch leads {leads.unique().tolist()} are not among the leads the "
                f"module was configured with ({self.scaler_leads})."
            )
        lead_idx = match.int().argmax(-1)  # (bs, n_vars), canonical variable order

        bank = self.scaler_bank.to(self.device)
        out, start = {}, 0
        for g in vl.GROUPS:
            n = len(self.variables[g])
            var_idx = torch.arange(n, device=self.device)
            out[g] = bank[g][lead_idx[:, start : start + n], var_idx]  # (bs, n, lev, 1, 1)
            start += n
        return TensorDict(out, batch_size=[])

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # Fine-tuning a model trained without lead conditioning: keep the embedder's
        # zero init instead of failing on its missing keys.
        if self.lead_embedder is not None and not any(
            k.startswith("lead_embedder.") for k in state_dict
        ):
            print("Checkpoint has no lead_embedder: keeping the current (zero-initialised) one.")
            metadata = getattr(state_dict, "_metadata", None)
            state_dict = OrderedDict(state_dict)
            for k, v in self.lead_embedder.state_dict().items():
                state_dict[f"lead_embedder.{k}"] = v
            if metadata is not None:
                state_dict._metadata = metadata
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def forward(self, batch, noisy_next_state, timesteps, pred_state=None, is_sampling=False):
        input_state = noisy_next_state
        conditional_keys = self.conditional.split("+")  # all the things we condition on

        if "prev" in conditional_keys:
            prev_state = batch["prev_state"]
            input_state = tensordict_cat([prev_state, input_state], dim=1)
        if "det" in conditional_keys:
            # allow to pass pred_state both from kwarg and batch for backwards compat.
            pred_state = batch.get("pred_state", pred_state)
            input_state = tensordict_cat([pred_state, input_state], dim=1)

        # Generate conditional embedding by combining embeddings from different time features.
        if self.cond_times_backward_compatible:
            # For old pretrained checkpoint, reproduce timestamp overflow error when using int32.
            device = batch["state"].device
            times = pd.to_datetime(
                batch["timestamp"].cpu().to(torch.int32).numpy() * 10**9
            ).tz_localize(None)
            month = torch.tensor(times.month).to(device)
            month_emb = self.month_embedder(month)
            hour = torch.tensor(times.hour).to(device)
            hour_emb = self.hour_embedder(hour)
            cond_emb = month_emb + hour_emb
        else:
            cond_emb = dit.get_combined_time_embedding(self.time_embedders, batch)

        if self.lead_embedder is not None:
            lead_emb = self.lead_embedder(self.batch_leads(batch))
            cond_emb = lead_emb if cond_emb is None else cond_emb + lead_emb

        timestep_emb = self.timestep_embedder(timesteps)
        cond_emb = timestep_emb if cond_emb is None else cond_emb + timestep_emb

        x = self.embedder.encode(batch["state"], input_state, batch.get("forcings", None))

        x = self.backbone(x, cond_emb)
        out = self.embedder.decode(x)  # we get tdict

        if self.var_mask is not None and self.prediction_type == "sample":
            # The clean residual of masked variables is 0 (see training_step), so
            # sampling drives them to exactly 0 instead of to an untrained output.
            out = tensordict_apply(torch.mul, out, self.var_mask.to(self.device))

        if is_sampling and self.prediction_type == "sample":
            sigmas = timesteps / self.noise_scheduler.config.num_train_timesteps
            sigmas = sigmas[:, None, None, None, None]  # shape (bs,)

            # to transform model_output=sample to output=noise - sample
            # Use tensordict_apply (not TensorDict's own arithmetic ops) because
            # noisy_next_state and out can have mismatched inferred batch_size
            # (e.g. (bs, n_vars) vs (bs,)), which makes TensorDict broadcast the
            # op into a bogus extra dimension instead of raising -- see
            # tensordict_cat's docstring for the same underlying quirk.
            out = tensordict_apply(lambda a, b: (a - b) / sigmas, noisy_next_state, out)

        return out

    def train(self, mode: bool = True):
        # Keep det_model (frozen pretrained ensemble, see __init__) in eval
        # mode regardless -- Lightning calls .train() on the whole module
        # (submodules included) at the start of every training epoch, which
        # would otherwise flip det_model's dropout/batchnorm back on.
        super().train(mode)
        if self.det_model is not None:
            self.det_model.eval()
        return self

    def training_step(self, batch, batch_nb):
        # sample timesteps
        device, bs = batch["state"].device, batch["state"].shape[0]

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bs,), device=device
        ).long()

        noise = batch["next_state"].apply(torch.randn_like)

        # by default
        next_state = batch["next_state"]
        pred_state = None

        if self.learn_residual == "default":
            next_state = batch["next_state"] - batch["state"]

        elif self.learn_residual == "pred":
            with torch.no_grad():
                if "pred_state" in batch:
                    pred_state = batch["pred_state"]
                elif self.mixed_leads:
                    raise ValueError(
                        "Per-variable leads need batch['pred_state'] from the prediction "
                        "stores; det_model(batch) only gives the 1-step prediction."
                    )
                else:
                    pred_state = self.det_model(batch).detach()
            next_state = batch["next_state"] - pred_state

        # remove nans in next_state for processing.
        next_state = tensordict_apply(lambda x: torch.nan_to_num(x, nan=0.0), next_state)

        if self.state_normalization:
            next_state = tensordict_apply(torch.mul, next_state, self.state_scaler_for(batch))

        if self.var_mask is not None:
            # Masked variables are not corrected: their target residual is 0. This
            # also keeps their true residuals out of the noisy model input, which
            # would be unavailable at inference.
            next_state = tensordict_apply(torch.mul, next_state, self.var_mask.to(self.device))

        # weighting scheme: logit normal
        if self.sd3_timestep_sampling:
            u = torch.normal(mean=0, std=1, size=(bs,), device="cpu").sigmoid()
            indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
        else:
            indices = timesteps.cpu()

        timesteps = self.noise_scheduler.timesteps[indices].to(device)

        schedule_timesteps = self.noise_scheduler.timesteps.to(device)

        sigmas = self.noise_scheduler.sigmas.to(
            device=device, dtype=next(iter(batch["state"].values())).dtype
        )

        # search in indices, needs to take minus because schedule_timesteps is
        # in descending order.
        step_indices = torch.searchsorted(-schedule_timesteps, -timesteps)
        sigma = sigmas[step_indices].flatten()[:, None, None, None, None]  # shape (bs,)

        noisy_next_state = noise.apply(lambda x: x * sigma) + next_state.apply(
            lambda x: x * (1.0 - sigma)
        )
        if self.prediction_type == "sample":
            target_state = next_state
        else:
            target_state = noise - next_state

        pred = self.forward(
            batch,
            noisy_next_state,
            timesteps,
            pred_state=pred_state,
        )
        # compute loss

        loss = self.loss(pred, target_state, timesteps)

        self.mylog(loss=loss)

        return loss

    def loss(self, pred, gt, timesteps=None, **kwargs):
        loss_coeffs = self.loss_coeffs.to(self.device)
        if self.prediction_type == "sample":
            # loss weighting strategy
            sigmas = timesteps / self.noise_scheduler.config.num_train_timesteps
            snr_weights = (1 - sigmas) / sigmas
            snr_weights = snr_weights.to(self.device)[:, None, None, None, None]
            loss_coeffs = loss_coeffs.apply(lambda x: x * snr_weights)

        # Mask loss where gt is NaN
        mask = tensordict_apply(lambda g: ~torch.isnan(g), gt)
        gt = tensordict_apply(lambda g: torch.nan_to_num(g, nan=0.0), gt)

        # Apply variable mask: no loss on variables the model does not correct.
        if self.var_mask is not None:
            loss_coeffs = tensordict_apply(torch.mul, loss_coeffs, self.var_mask.to(self.device))

        if self.use_masked_loss:
            pred = pred * mask
            weighted_error = (pred - gt).abs().pow(self.pow).mul(loss_coeffs)
            weighted_error = weighted_error.sum() / mask.sum()  # mean
            loss = sum(weighted_error.values())
        else:
            weighted_error = (pred - gt).abs().pow(self.pow).mul(loss_coeffs).mean()
            loss = sum(weighted_error.values())
        return loss

    def sample(
        self,
        batch,
        seed=None,
        num_steps=None,
        disable_tqdm=False,
        scale_input_noise=None,
        s_churn=None,
        **kwargs,
    ):
        """
        kwargs args are fed to scheduler_step
        """

        scheduler = self.inference_scheduler
        num_steps = num_steps or self.cfg.inference.num_steps
        scheduler.set_timesteps(num_steps)

        # get args to scheduler
        scheduler_kwargs = dict(s_churn=s_churn or self.cfg.inference.s_churn)
        scheduler_kwargs.update(kwargs)

        generator = torch.Generator(device=self.device)

        if seed is not None:
            generator.manual_seed(seed)

        noisy_state = batch["state"].apply(
            lambda x: torch.empty_like(x).normal_(generator=generator)
        )

        scale_input_noise = scale_input_noise or getattr(
            self.cfg.inference, "scale_input_noise", None
        )
        if scale_input_noise is not None:
            noisy_state = noisy_state * scale_input_noise

        pred_state = None
        if self.learn_residual == "pred":
            with torch.no_grad():
                if "pred_state" in batch:
                    pred_state = batch["pred_state"]
                elif self.mixed_leads:
                    raise ValueError(
                        "Per-variable leads need batch['pred_state'] from the prediction "
                        "stores; det_model(batch) only gives the 1-step prediction."
                    )
                else:
                    pred_state = self.det_model(batch).detach()

        loop_batch = {k: v for k, v in batch.items() if "next" not in k}  # ensures no data leakage

        with torch.no_grad():
            for t in tqdm(scheduler.timesteps, disable=disable_tqdm):
                # 1. predict noise model_output
                pred = self.forward(
                    loop_batch,
                    noisy_state,
                    timesteps=torch.tensor([t]).to(self.device),
                    pred_state=pred_state,
                    is_sampling=True,
                )

                # due to weird behavior of scheduler we need to use the following
                step_index = getattr(scheduler, "_step_index", None)

                def scheduler_step(*args, **kwargs):
                    out = scheduler.step(*args, **kwargs)
                    if hasattr(scheduler, "_step_index"):
                        scheduler._step_index = step_index
                    return out.prev_sample

                noisy_state = tensordict_apply(
                    scheduler_step, pred, t, noisy_state, **scheduler_kwargs
                )
                # at the end
                if step_index is not None:
                    scheduler._step_index = step_index + 1

        final_state = noisy_state.detach()

        if self.state_normalization:
            final_state = tensordict_apply(torch.div, final_state, self.state_scaler_for(batch))

        if self.var_mask is not None:
            # Exactly 0 already for prediction_type="sample" (see forward), but
            # not for other prediction types.
            final_state = tensordict_apply(torch.mul, final_state, self.var_mask.to(self.device))

        if self.learn_residual == "default":
            # tensordict_apply, not TensorDict's own "+" -- see the comment on
            # the sigmas branch above for why raw TensorDict arithmetic is unsafe here.
            final_state = tensordict_apply(torch.add, batch["state"], final_state)

        elif self.learn_residual == "pred":
            final_state = tensordict_apply(torch.add, pred_state, final_state)

        return final_state

    def sample_rollout(
        self,
        batch,
        batch_nb=0,
        member=0,
        iterations=1,
        disable_tqdm=False,
        return_format="tensordict",
        update_fnc=None,
        **kwargs,
    ):
        """Multistep rollout.

        batch: input batch with state, prev_state, forcings, timestamp, lead_time_hours
        batch_nb: index of the batch, used to set the seed
        member: index of the ensemble member, used to set the seed
        iterations: number of steps to rollout
        disable_tqdm: whether to disable the tqdm progress bar
        update_fnc: function to update the batch after each sample.
            If None, the batch is updated with the previous state and timestamp and forcings are kept the same.
        return_format: "tensordict" or "list"
        """

        torch.set_grad_enabled(False)

        preds_future = []
        loop_batch = {k: v for k, v in batch.items()}

        # self.trainer raises (rather than returning None) when unattached, so
        # check the underlying _trainer attribute directly.
        if self._trainer is None:
            assert "dataset" in kwargs.keys()
            ds = kwargs.pop("dataset")
        else:
            if self.trainer.training:
                ds = self.trainer.train_dataloader.dataset
            elif self.trainer.validating or self.trainer.sanity_checking:
                # sanity_checking is a separate RunningStage from validating --
                # Lightning's pre-fit sanity check also runs validation_step
                # (and thus sample_rollout) against val_dataloaders.
                ds = self.trainer.val_dataloaders.dataset
            else:
                ds = self.trainer.test_dataloaders.dataset

        for i in tqdm(range(iterations), disable=disable_tqdm):
            seed_i = member + 1000 * i + batch_nb * 10**6
            sample = self.sample(loop_batch, seed=seed_i, disable_tqdm=True, **kwargs)
            preds_future.append(sample)

            advance_batch(loop_batch, sample, dataset=ds, nan_mask=loop_batch["nan_mask"])

        if return_format == "list":
            return preds_future

        preds_future = torch.stack(preds_future, dim=1)

        return preds_future

    def validation_step(self, batch, batch_nb):
        # for the validation, we make some generations and log them
        val_num_members = self.cfg.val.num_members
        val_rollout_iterations = self.cfg.val.metrics_kwargs.rollout_iterations
        samples = [
            self.sample_rollout(
                batch,
                batch_nb=batch_nb,
                iterations=val_rollout_iterations,
                member=j,
                disable_tqdm=True,
            )
            for j in tqdm(range(val_num_members))
        ]
        denormalize = self.trainer.val_dataloaders.dataset.denormalize
        inv_log = self.trainer.val_dataloaders.dataset.invert_log_transform
        for metric in self.val_metrics:
            metric.update(
                inv_log(denormalize(batch["future_states"][:, :val_rollout_iterations])),
                [inv_log(denormalize(sample)) for sample in samples],
            )
        self.validation_samples[batch_nb] = [samples[0][:, 0], samples[1][:, 0]]

    def on_validation_epoch_end(self):
        for metric in self.val_metrics:
            scores = metric.compute()
            self.log_dict(scores, sync_dist=True)  # dont put on_epoch = True here
            print(scores)
            metric.reset()
        self.validation_samples.clear()

    def on_test_epoch_start(self):
        dataset = self.trainer.test_dataloaders.dataset
        self.test_outputs = []

        suffix = getattr(self.cfg.inference, "test_filename_suffix", "")
        now = datetime.today().strftime("%m%d%H%M")
        self.test_filename = f"{dataset.domain}-{now}-num_steps={self.cfg.inference.num_steps}-members={self.cfg.inference.num_members}-{suffix}.zarr"
        Path("evalstore").joinpath(self.name).mkdir(exist_ok=True, parents=True)
        if self.cfg.inference.save_test_outputs:
            self.zarr_writer = zarr.ZarrIterativeWriter(
                Path("evalstore") / self.name / self.test_filename
            )

        if self.mixed_leads and self.cfg.inference.rollout_iterations > 1:
            raise NotImplementedError(
                "Per-variable leads: test rollouts need a lagged det rollout, not advance_batch."
            )

        if self.cfg.inference.save_test_outputs == "without_metrics":
            return
        # If computing metrics, check if rollout_iterations set correctly.
        if (
            not dataset.multistep >= self.cfg.inference.rollout_iterations
        ):  # Need groundtruth for all steps.
            raise ValueError(
                f"Dataset multistep ({dataset.multistep}) is smaller than "
                f"module.inference.rollout_iterations ({self.cfg.inference.rollout_iterations}). "
                f"Please ensure ++dataloader.test_args.multistep is at least {self.cfg.inference.rollout_iterations}."
            )
        if (
            self.cfg.inference.rollout_iterations
            != self.cfg.inference.metrics_kwargs.rollout_iterations
        ):
            raise ValueError(
                "module.inference.rollout_iterations must match module.inference.metrics_kwargs.rollout_iterations due to how metrics are instantiated."
            )

    def test_step(self, batch, batch_nb):
        dataset = self.trainer.test_dataloaders.dataset

        samples = [
            self.sample_rollout(
                batch,
                batch_nb=batch_nb,
                iterations=self.cfg.inference.rollout_iterations,
                member=j,
                disable_tqdm=True,
            )
            for j in range(self.cfg.inference.num_members)
        ]

        if self.cfg.inference.save_test_outputs:
            import xarray as xr

            xr_dataset_list = [
                dataset.convert_trajectory_to_xarray(
                    sample,
                    timestamp=batch["timestamp"],
                    denormalize=True,
                    levels=[300, 500, 700, 850],
                )
                for sample in samples
            ]
            xr_dataset = xr.concat(
                xr_dataset_list,
                pd.Index(
                    list(range(self.cfg.inference.num_members)), name="number"
                ),  # weirdy the dimension is named "number"
            )
            self.zarr_writer.write(xr_dataset, append_dim="time")

        # compute metrics
        if self.cfg.inference.save_test_outputs != "without_metrics":
            rollout_iterations = min(
                dataset.multistep, self.cfg.inference.metrics_kwargs.rollout_iterations
            )

            for metric in self.test_metrics.values():
                inv_log = dataset.invert_log_transform

                metric.update(
                    inv_log(dataset.denormalize(batch["future_states"][:, :rollout_iterations])),
                    [
                        inv_log(dataset.denormalize(sample))
                        for sample in samples[:rollout_iterations]
                    ],
                )

        if hasattr(self, "zarr_writer") and not (batch_nb + 1) % 2:
            self.zarr_writer.to_netcdf(dump_id=batch_nb)
        # log 24h metrics
        return None

    def on_test_epoch_end(self):
        # save results
        if self.cfg.inference.save_test_outputs and self.zarr_writer.path.exists():
            self.zarr_writer.to_netcdf(dump_id="final")

        if self.cfg.inference.save_test_outputs == "without_metrics":
            return

        all_metrics = {}
        for metric in self.test_metrics.values():
            scores = metric.compute()

            self.log_dict(scores, sync_dist=True)  # dont put on_epoch = True here
            all_metrics.update(scores)
            metric.reset()
        all_metrics["hparams"] = dict(self.cfg.inference)

        fname = self.test_filename.replace(".zarr", "_metrics.pt")
        torch.save(all_metrics, Path("evalstore") / self.name / fname)

    def configure_optimizers(self):
        print("configure optimizers")
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )

        sched = diffusers.optimization.get_cosine_schedule_with_warmup(
            opt,
            num_warmup_steps=self.num_warmup_steps,
            num_training_steps=self.num_training_steps,
            num_cycles=self.num_cycles,
        )
        sched = {
            "scheduler": sched,
            "interval": "step",  # or 'epoch'
            "frequency": 1,
        }
        return [opt], [sched]
