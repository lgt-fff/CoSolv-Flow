"""DDIM for VBD's normalized clean-action predictor."""
import torch
from vbd.model.model_utils import roll_out
from vbd.sim_agent.sim_actor import VBDTest


@torch.no_grad()
def sample_ddim(model: VBDTest, batch: dict, ddim_steps: int = 10,
                x_t: torch.Tensor | None = None, eta: float = 0., save_history: bool = False,
                return_attn: bool = False, guide_fn=None, guide_start_k: int = 0) -> dict:
    scheduler = model.noise_scheduler
    if model.training or model._prediction_type != 'sample':
        raise ValueError('DDIM needs an eval-mode VBD with prediction_type=sample')
    if not (1 <= ddim_steps <= scheduler.num_steps and 0 <= eta <= 1):
        raise ValueError('invalid DDIM time grid or eta')
    context = model.encoder(model.batch_to_device(dict(batch), model.device), return_attn=return_attn or guide_fn is not None)
    shape = (len(context['agents']), model._agents_len, model._future_len // model._action_len, 2)
    x = torch.randn(shape, device=model.device) if x_t is None else x_t.to(model.action_mean)
    if x.shape != shape:
        raise ValueError(f'expected initial noise of shape {shape}')
    alpha = scheduler.alphas_cumprod.to(x)
    grid = [round((scheduler.num_steps - 1) * (1 - i / max(ddim_steps - 1, 1))) for i in range(ddim_steps)]
    nfe = 0
    if save_history:
        history = [x.clone()]
    for step_i, (t, prev) in enumerate(zip(grid, grid[1:] + [-1])):
        pred = model.forward_denoiser(context, x, t, rollout_add_noise=False)
        nfe += 1
        clean = pred['denoised_actions_normalized']
        if guide_fn is not None and step_i >= int(guide_start_k):
            with torch.enable_grad():
                clean = guide_fn(
                    x, x.new_full((shape[0], 1, 1, 1), float(t) / max(scheduler.num_steps - 1, 1)),
                    clean, context, step_i,
                )
        if prev < 0:
            x = clean
        else:
            a, ap = alpha[t], alpha[prev]
            noise_var = (1 - a).clamp_min(1e-8)
            eps = (x - a.sqrt() * clean) / noise_var.sqrt()
            var = eta ** 2 * ((1 - ap) / noise_var * (1 - a / ap.clamp_min(1e-8))).clamp_min(0)
            x = ap.sqrt() * clean + (1 - ap - var).clamp_min(0).sqrt() * eps
            if eta:
                x = x + var.sqrt() * torch.randn_like(x)
        if save_history:
            history.append(x)
    actions = model.unnormalize_actions(x)
    traj = roll_out(context['agents'][:, :model._agents_len, -1], actions,
                    action_len=model._action_len, global_frame=True, add_noise=False)
    result = dict(denoised_actions_normalized=x, denoised_actions=actions, denoised_trajs=traj, nfe=nfe)
    if save_history:
        result['history'] = torch.stack(history)
    if return_attn and 'last_self_attn' in context:
        result['last_self_attn'] = context['last_self_attn']
    if guide_fn is not None and hasattr(guide_fn, 'diagnostics'):
        result['guidance'] = guide_fn.diagnostics
    return result
