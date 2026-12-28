"""Conditional action flow. Time runs from Gaussian noise (0) to data (1)."""
import math

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn import functional as F

from vbd.model.VBD import VBD
from vbd.model.model_utils import inverse_kinematics, roll_out
from vbd.model.modules import Denoiser, Encoder, TransformerDecoder


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        if dim % 2:
            raise ValueError('expected an even embedding dimension')
        freq = torch.exp(-math.log(10000.) * torch.arange(dim // 2) / (dim // 2))
        self.register_buffer('freq', freq)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau):
        phase = tau[..., None] * (2 * math.pi) * self.freq
        return self.mlp(torch.cat((phase.sin(), phase.cos()), dim=-1))


class FlowDenoiser(Denoiser):
    """Use VBD's forward path, replacing only the diffusion time lookup."""
    def __init__(self, future_len, agents_len, action_len, input_dim=5):
        nn.Module.__init__(self)
        self._agents_len, self._action_len, self._input_dim = agents_len, action_len, input_dim
        self.noise_level_embedding = SinusoidalTimeEmbedding(256)
        self.decoder = TransformerDecoder(future_len, agents_len, action_len, input_dim=input_dim)


class CoSolvFlow(pl.LightningModule):
    # Share the exact VBD training schedule, state/yaw loss and action scaling.
    configure_optimizers = VBD.configure_optimizers
    denoise_loss = VBD.denoise_loss
    normalize_actions = VBD.normalize_actions
    unnormalize_actions = VBD.unnormalize_actions
    batch_to_device = VBD.batch_to_device

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self._agents_len = cfg['agents_len']
        self._future_len, self._action_len = cfg['future_len'], cfg['action_len']
        self._encoder_version = cfg.get('encoder_version', 'v2')
        self._train_encoder = cfg.get('train_encoder', True)
        self._train_denoiser = cfg.get('train_denoiser', True)
        self._with_predictor, self.predictor = False, None
        self._rollout_add_noise = cfg.get('rollout_add_noise', False)
        self.clamp_val = cfg.get('clamp_value', 5.)
        self.flow_target = cfg.get('flow_target', 'x1')
        self.lambda_act = cfg.get('lambda_act', 0.5)
        self.lambda_traj = cfg.get('lambda_traj', .5)
        self.vel_loss = cfg.get('vel_loss', 'smooth_l1')
        self.time_sampling = cfg.get('time_sampling', 'logit_normal')
        self.perturb_xy = cfg.get('state_perturb_xy', 0.)
        self.perturb_yaw = cfg.get('state_perturb_yaw', 0.)
        if self.time_sampling not in ('uniform', 'logit_normal') or self.vel_loss not in ('mse', 'smooth_l1'):
            raise ValueError('invalid flow time sampling or velocity loss')
        if self.flow_target not in ('x1', 'velocity'):
            raise ValueError('flow_target must be x1 or velocity')
        if self._encoder_version not in ('v1', 'v2') or self._future_len % self._action_len:
            raise ValueError('invalid encoder version or action horizon')
        if min(self.perturb_xy, self.perturb_yaw) < 0 or min(cfg['action_std']) <= 0:
            raise ValueError('invalid perturbation or normalization scale')
        self.encoder = Encoder(layers=cfg['encoder_layers'], version=self._encoder_version)
        self.denoiser = FlowDenoiser(self._future_len, self._agents_len, self._action_len,
                                     cfg.get('embeding_dim', 5))
        self.register_buffer('action_mean', torch.tensor(cfg['action_mean'], dtype=torch.float32))
        self.register_buffer('action_std', torch.tensor(cfg['action_std'], dtype=torch.float32))

    def sample_time(self, size):
        shape = (size, 1, 1, 1)
        if self.time_sampling == 'uniform':
            return torch.empty(shape, device=self.device).uniform_(1e-4, 1 - 1e-4)
        return torch.randn(shape, device=self.device).sigmoid().clamp(1e-4, 1 - 1e-4)

    def perturb(self, batch):
        if not self.training or not (self.perturb_xy or self.perturb_yaw):
            return batch
        # v1 consumes the relative history window, so perturb its valid poses.
        # v2 consumes local velocity and dimensions. Perturb only its endpoint
        # pose so the derived local velocity changes while dimensions stay intact.
        # Refresh cached relations from the perturbed endpoint, leaving map and GT
        # tensors untouched. Keep the original batch completely isolated.
        result = dict(batch)
        hist = batch['agents_history'].clone()
        valid = hist[..., :5].ne(0).any(-1, keepdim=True)
        if self._encoder_version == 'v2':
            valid[:, :, :-1] = False
        xy_noise = torch.randn_like(hist[..., :2]) * self.perturb_xy
        yaw_noise = torch.randn_like(hist[..., 2:3]) * self.perturb_yaw
        hist[..., :2] = hist[..., :2] + xy_noise * valid
        hist[..., 2:3] = hist[..., 2:3] + yaw_noise * valid
        result['agents_history'] = hist
        base_rel = batch['relations'].clone()
        hist = hist[:, :self._agents_len]
        pose_valid = hist[:, :, -1, :5].ne(0).any(-1)
        yaw, x, y = hist[:, :, -1, 2], hist[:, :, -1, 0], hist[:, :, -1, 1]
        dx = x[:, :, None] - x[:, None, :]
        dy = y[:, :, None] - y[:, None, :]
        c, sn = yaw.cos()[:, :, None], yaw.sin()[:, :, None]
        local_x, local_y = dx*c + dy*sn, -dx*sn + dy*c
        angle = yaw[:, :, None] - yaw[:, None, :]
        local_yaw = torch.atan2(angle.sin(), angle.cos())
        relative = torch.stack((local_x, local_y, local_yaw), dim=-1)
        pair_mask = pose_valid[:, :, None] & pose_valid[:, None, :]
        base_rel[:, :self._agents_len, :self._agents_len, :3] = torch.where(
            pair_mask[..., None], relative,
            base_rel[:, :self._agents_len, :self._agents_len, :3])
        result['relations'] = base_rel
        return result

    def forward(self, context, u, tau):
        times = tau.reshape(u.size(0), 1).expand(-1, self._agents_len)
        return self.denoiser(context, self.unnormalize_actions(u), times,
                             rollout_add_noise=self._rollout_add_noise)

    def decode(self, context, clean):
        clean = clean.clamp(-self.clamp_val, self.clamp_val)
        actions = self.unnormalize_actions(clean)
        traj = roll_out(context['agents'][:, :self._agents_len, -1], actions,
                        action_len=self._action_len, global_frame=True, add_noise=False)
        return dict(denoised_trajs=traj, denoised_actions=actions, denoised_actions_normalized=clean)

    def _predict_x1_and_vel(self, context, u, tau):
        """Return the clean endpoint and equivalent ODE velocity."""
        if self.flow_target == 'velocity':
            velocity = self(context, u, tau)
            x1 = (u + (1 - tau) * velocity).clamp(-self.clamp_val, self.clamp_val)
        else:
            x1 = self(context, u, tau).clamp(-self.clamp_val, self.clamp_val)
            velocity = (x1 - u) / (1.0 - tau).clamp_min(1e-4)
        return x1, velocity

    def forward_and_get_loss(self, batch, prefix='', *, tau=None, u0=None):
        future = batch['agents_future'][:, :self._agents_len]
        valid = future.sum(-1).ne(0)  # same convention as VBD on WaymaxDataset
        interest = batch['agents_interested'][:, :self._agents_len]
        gt, action_valid = inverse_kinematics(future, valid, dt=.1, action_len=self._action_len)
        mask = action_valid & (interest[..., None] > 0)
        u1 = self.normalize_actions(gt).clamp(-self.clamp_val, self.clamp_val)
        tau = self.sample_time(len(future)) if tau is None else tau
        u0 = torch.randn_like(u1) if u0 is None else u0
        u = (1 - tau) * u0 + tau * u1
        context = self.encoder(self.perturb(batch))
        criterion = F.mse_loss if self.vel_loss == 'mse' else F.smooth_l1_loss
        if self.flow_target == 'x1':
            u1_pred = self(context, u, tau)
            error = criterion(u1_pred, u1, reduction='none').mean(-1)
            act_loss = (error * mask).sum() / mask.sum().clamp(min=1)
            traj = self.decode(context, u1_pred)['denoised_trajs']
            state, yaw = self.denoise_loss(traj, future, valid, interest)
            total = state + yaw + self.lambda_act * act_loss
            target_metric = {'act_loss': act_loss}
        else:
            velocity = self(context, u, tau)
            error = criterion(velocity, u1 - u0, reduction='none').mean(-1)
            vel_loss = (error * mask).sum() / mask.sum().clamp(min=1)
            traj = self.decode(context, u + (1 - tau) * velocity)['denoised_trajs']
            state, yaw = self.denoise_loss(traj, future, valid, interest)
            total = vel_loss + self.lambda_traj * (state + yaw)
            target_metric = {'vel_loss': vel_loss}
        with torch.no_grad():
            # Match VBD's top-8 diagnostic. Empty subsets contribute zero.
            active = valid[:, :8, 1:] & (interest[:, :8, None] > 0)
            dist = torch.linalg.vector_norm(traj[:, :8, :, :2] - future[:, :8, 1:, :2], dim=-1)
            ade = (dist * active).sum() / active.sum().clamp(min=1)
            fde = (dist[..., -1] * active[..., -1]).sum() / active[..., -1].sum().clamp(min=1)
        values = dict(loss=total, state_loss=state, yaw_loss=yaw,
                      denoise_ADE=ade, denoise_FDE=fde, **target_metric)
        return total, {prefix + k: v.detach() for k, v in values.items()}

    def _step(self, batch, train):
        loss, metrics = self.forward_and_get_loss(batch, 'train/' if train else 'val/')
        if not torch.isfinite(torch.stack(list(metrics.values()))).all():
            raise FloatingPointError(f'Non-finite metrics at step {self.global_step}: {metrics}')
        self.log_dict(metrics, on_step=train, on_epoch=True, sync_dist=True,
                      batch_size=len(batch['agents_history']))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, True)

    def validation_step(self, batch, batch_idx):
        return self._step(batch, False)

    @torch.no_grad()
    def sample_ode(self, batch: dict, ode_steps: int = 8, solver: str = 'euler',
                   x_0: torch.Tensor | None = None, return_attn: bool = False,
                   guide_fn=None, save_history: bool = False,
                   guide_start_k: int = 0) -> dict:
        """Integrate normalized controls. The optional hook corrects the full-step slope once.

        Args:
            guide_start_k: First 0-indexed ODE step at which `guide_fn` is activated (P1-2 ablation: 0/2/4).
        """
        if solver not in ('euler', 'midpoint') or ode_steps < 1:
            raise ValueError('expected euler or midpoint and a positive step count')
        context = self.encoder(self.batch_to_device(dict(batch), self.device), return_attn=return_attn)
        shape = (len(context['agents']), self._agents_len, self._future_len // self._action_len, 2)
        u = torch.randn(shape, device=self.device) if x_0 is None else x_0.to(self.device)
        if u.shape != shape:
            raise ValueError(f'expected initial controls of shape {shape}')
        dt, nfe = 1. / ode_steps, 0
        if save_history:
            history = [u.clone()]
        for k in range(ode_steps):
            tau = u.new_full((shape[0], 1, 1, 1), k * dt)
            x1, v = self._predict_x1_and_vel(context, u, tau)
            nfe += 1
            do_guide = (guide_fn is not None) and (k >= int(guide_start_k))
            if solver == 'midpoint':
                u_mid = u + (.5 * dt) * v
                tau_mid = tau + .5 * dt
                x1_mid, v_mid = self._predict_x1_and_vel(context, u_mid, tau_mid)
                nfe += 1
                if do_guide:
                    with torch.enable_grad():
                        # P2-1 fix: pass tau_mid & u_mid consistently at midpoint, then keep full-step secant slope to x1_corr
                        x1_corr = guide_fn(u_mid, tau_mid, x1_mid, context, k).clamp(-self.clamp_val, self.clamp_val)
                    v_mid = (x1_corr - u) / (1 - tau).clamp_min(1e-4)
                u = u + dt * v_mid
            else:
                if do_guide:
                    with torch.enable_grad():
                        x1 = guide_fn(u, tau, x1, context, k).clamp(-self.clamp_val, self.clamp_val)
                    v = (x1 - u) / (1 - tau).clamp_min(1e-4)
                u = x1 if k == ode_steps - 1 else u + dt * v
            if save_history:
                history.append(u)
        result = self.decode(context, u)
        result['nfe'] = nfe
        if return_attn:
            result['last_self_attn'] = context['last_self_attn']
        if save_history:
            result['history'] = torch.stack(history)
        if guide_fn is not None and hasattr(guide_fn, 'diagnostics'):
            result['guidance'] = guide_fn.diagnostics
        return result
