"""Algorithm 1: Stackelberg Bilevel Corridor Pruning + 5-Line Closed-Form Flow-Space DT-CBF Projection.

Step 5 upgrades (post P0/P1/P2 audit):
  - P0-1: Two-stage risk aggregation for background collision & road-edge offroad (time-axis
    Boltzmann softmin/softmax -> top-k / softmax pair aggregation), eliminating ~800x mean
    gradient dilution and logging worst-pair clearance & curb excursion diagnostics.
  - P0-2: Explicit `corridor_infeasible` branch: when `corridors['valid_mask']` is all-False,
    never disguise `fallback_idx` as a valid corridor; disable adversarial pressure and apply
    labeled emergency protective CBF only, recording `corridor_infeasible`, `fallback_used`,
    `fallback_violation`, and `n_valid_corridors=0`.
  - P1-1: Explicit `(scene_id, replan_id)` static geometry cache + configurable dynamic
    `passive_refresh_stride` (default 1 = refresh `passive_trajs` & `open_idx` every guided
    ODE step; supports 1/2/4 or 0 for frozen-at-step-0 ablation).
  - P1-3: Single shared `_raw_corridor_clearances_lead` pass + single autograd graph for both
    `c_adv_all` and `c_cbf_all` (eliminating 2x redundant 3-circle clearance & autograd work).
  - P1-6: Dynamic speed-adaptive SDF crop radius with automatic full-roadgraph fallback.
  - P2-2: Explicit post-clipping linearized residual tracking (`lin_resid_before`,
    `lin_resid_proj`, `lin_resid_after`, `clip_active`, `proj_feasible_after_clip`,
    `proj_infeasible`).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vbd.model.model_utils import roll_out

from .geometry import RoadGraphSDF, pairwise_three_circle_clearance


def boltzmann_softmin(values: torch.Tensor, kappa: float, dim: int = -1) -> torch.Tensor:
    """Density-unbiased smooth minimum: strictly satisfies min(x) <= softmin(x) <= mean(x)."""
    w = torch.softmax(-float(kappa) * values, dim=dim)
    return (w * values).sum(dim=dim)


def boltzmann_softmax(values: torch.Tensor, beta: float, dim: int = -1) -> torch.Tensor:
    """Density-unbiased smooth maximum: strictly satisfies mean(x) <= softmax(x) <= max(x)."""
    w = torch.softmax(float(beta) * values, dim=dim)
    return (w * values).sum(dim=dim)


def select_leader_agents(
    context: dict[str, torch.Tensor],
    ego_slot: int = 0,
    selector: str = 'corridor_attn',
    k_ag: int = 2,
    max_distance: float = 45.0,
    agents_len: int = 32,
    corr_trajs: torch.Tensor | None = None,
    w_attn: float = 0.25,
) -> torch.Tensor:
    """Select Top-K_ag valid nearby interactive background vehicles relative to `ego_slot`.

    Selectors:
      - 'corridor_attn' (default, Step 5.6 P0): prioritizes vehicles whose 3.5s constant-velocity
        extrapolation comes closest to ego's forward escape corridors, filtering/heavily down-weighting
        already-passed trailing vehicles (longitudinal offset < -4.0 m and non-closing), fused with
        normalized transformer self-attention.
      - 'attention': legacy pure transformer self-attention + inverse distance (kept for ablation).
      - 'ttc': inverse distance + inverse TTC (kept for ablation).
    """
    agents = context['agents'][:, :agents_len, -1]
    device = agents.device
    A = agents.shape[1]
    xy = agents[0, :, :2]
    yaw = agents[0, :, 2]
    vel = agents[0, :, 3:5]
    valid = agents[0, :, :5].ne(0).any(dim=-1)

    if not (0 <= ego_slot < A) or not bool(valid[ego_slot]):
        return torch.empty(0, dtype=torch.long, device=device)

    rel_xy = xy - xy[ego_slot:ego_slot + 1]
    dist = torch.linalg.vector_norm(rel_xy, dim=-1)

    is_vehicle = torch.ones(A, dtype=torch.bool, device=device)
    if 'agents_type' in context:
        atypes = context['agents_type'].reshape(-1)
        if atypes.numel() >= A:
            is_vehicle = atypes[:A].to(device) == 1

    mask = valid & is_vehicle & (dist <= float(max_distance))
    mask[ego_slot] = False
    if not mask.any():
        mask = valid & (dist <= float(max_distance))
        mask[ego_slot] = False
    if not mask.any():
        return torch.empty(0, dtype=torch.long, device=device)

    # Normalized attention score (0..1 over masked candidates) if available
    norm_attn = torch.zeros(A, dtype=torch.float32, device=device)
    if context.get('last_self_attn') is not None:
        attn = context['last_self_attn']
        attn_map = attn[0].mean(dim=0) if attn.ndim == 4 else attn[0]
        raw_attn = attn_map[ego_slot, :A].to(dtype=torch.float32)
        if mask.any():
            a_min = raw_attn[mask].min()
            a_max = raw_attn[mask].max()
            if float((a_max - a_min).item()) > 1e-8:
                norm_attn = ((raw_attn - a_min) / (a_max - a_min)).clamp(0.0, 1.0)

    if selector == 'corridor_attn':
        ego_yaw = yaw[ego_slot]
        fwd_vec = torch.stack((torch.cos(ego_yaw), torch.sin(ego_yaw)))  # [2]
        long_proj = (rel_xy * fwd_vec[None, :]).sum(dim=-1)              # >0 in front of ego, <0 behind
        rel_vel = vel - vel[ego_slot:ego_slot + 1]
        closing = -(rel_xy * rel_vel).sum(dim=-1) / dist.clamp_min(0.5)  # >0 approaching ego

        # Already-passed trailing vehicles (behind >4m and not rapidly catching up) get heavily down-weighted
        passed_behind = (long_proj < -4.0) & (closing < 1.5)
        front_or_closing = mask & (~passed_behind)
        eff_mask = front_or_closing if front_or_closing.any() else mask

        # Compute min distance between 3.5s CV extrapolation of each candidate & ego valid corridor points
        t_grid = torch.linspace(0.0, 3.5, steps=8, device=device, dtype=torch.float32)  # [8]
        cand_trajs = xy[:, None, :] + vel[:, None, :] * t_grid[None, :, None]           # [A, 8, 2]
        if corr_trajs is not None and corr_trajs.numel() > 0:
            # Sample 8 points along every valid corridor: [M, 8, 2]
            H_c = corr_trajs.shape[1]
            c_idx = torch.linspace(0, H_c - 1, steps=8, device=device).long()
            c_pts = corr_trajs[:, c_idx, :2].to(device=device, dtype=torch.float32)     # [M, 8, 2]
            # Time-aligned distance [A, M, 8] + spatial nearest distance [A, M*8]
            d_time = torch.linalg.vector_norm(cand_trajs[:, None, :, :] - c_pts[None, :, :, :], dim=-1).amin(dim=(-2, -1))
            c_flat = c_pts.reshape(-1, 2)
            d_space = torch.linalg.vector_norm(cand_trajs[:, :, None, :] - c_flat[None, None, :, :], dim=-1).amin(dim=(-2, -1))
            d_corr_min = 0.65 * d_time + 0.35 * d_space
        else:
            ego_extrap = xy[ego_slot:ego_slot + 1, :] + vel[ego_slot:ego_slot + 1, :] * t_grid[:, None]  # [8, 2]
            d_corr_min = torch.linalg.vector_norm(cand_trajs - ego_extrap[None, :, :], dim=-1).amin(dim=-1)

        score = 1.0 / (d_corr_min + 1.5) + float(w_attn) * norm_attn
        # Slight tie-break boost for actively closing vehicles
        score = score + 0.05 * closing.clamp(min=0.0, max=10.0) / 10.0
        score = torch.where(passed_behind, score * 0.05, score)
        use_mask = eff_mask
    elif selector == 'attention' and context.get('last_self_attn') is not None:
        attn = context['last_self_attn']
        attn_map = attn[0].mean(dim=0) if attn.ndim == 4 else attn[0]
        score = attn_map[ego_slot, :A].to(dtype=torch.float32) + 1e-4 / (dist + 1.0)
        use_mask = mask
    else:
        rel_vel = vel - vel[ego_slot:ego_slot + 1]
        closing = -(rel_xy * rel_vel).sum(dim=-1) / dist.clamp_min(0.5)
        ttc = torch.where(closing > 0.2, dist / closing.clamp_min(0.2), torch.full_like(dist, 20.0))
        score = 1.0 / (dist + 1.0) + 1.0 / (ttc + 1.0)
        use_mask = mask

    kk = min(int(k_ag), int(use_mask.sum().item()))
    if kk <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    score = score.masked_fill(~use_mask, -1e9)
    return torch.topk(score, k=kk, dim=-1).indices


class CoSolvGuidance:
    """Stackelberg Bilevel Corridor Pruning + Closed-Form Flow-Space DT-CBF Projection."""

    VALID_MODES = ('cosolv_cbf', 'soft_penalty', 'single_feas', 'hard_coll')

    def __init__(
        self,
        sdf: RoadGraphSDF | None = None,
        corridors: dict[str, Any] | None = None,
        ego_slot: int = 0,
        mode: str = 'cosolv_cbf',
        alpha: float = 2.0,
        k_ag: int = 2,
        inner_steps: int = 3,
        eta: float = 0.45,
        rho: float = 0.05,
        kappa_cbf: float = 8.0,
        kappa_adv: float = 3.0,
        beta_resp: float = 2.0,
        beta_cbf: float = 10.0,
        lambda_prune: float = 0.5,
        d_target: float = 0.5,
        d_safe: float = 1.2,
        gamma_cbf: float = 0.5,
        beta_soft: float = 2.0,
        w_bg_coll: float = 2.5,
        w_bg_offroad: float = 2.5,
        w_smooth: float = 0.02,
        bg_alpha_scale: float = 0.5,
        bg_safe_margin: float = 0.65,
        bg_topk_pairs: int = 4,
        delta_max: float = 0.8,
        clamp_val: float = 5.0,
        selector: str = 'corridor_attn',
        action_mean: tuple[float, float] = (0.0, 0.0),
        action_std: tuple[float, float] = (1.0, 0.15),
        action_len: int = 2,
        horizon_steps: int = 40,
        sdf_crop_radius: float = 65.0,
        g_norm_min: float = 1e-4,
        use_three_circle: bool = True,
        passive_refresh_stride: int = 1,
        scene_id: str | None = None,
        replan_id: int | None = None,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f'mode must be one of {self.VALID_MODES}, got {mode}')
        self.sdf = sdf
        self.corridors = corridors
        self.ego_slot = int(ego_slot)
        self.mode = mode
        self.alpha = float(alpha)
        self.k_ag = 1 if mode == 'single_feas' else int(k_ag)
        self.inner_steps = int(inner_steps)
        self.eta = float(eta)
        self.rho = float(rho)
        self.kappa_cbf = float(kappa_cbf)
        self.kappa_adv = float(kappa_adv)
        self.beta_resp = float(beta_resp)
        self.beta_cbf = float(beta_cbf)
        self.lambda_prune = float(lambda_prune)
        self.d_target = float(d_target)
        self.d_safe = float(d_safe)
        self.gamma_cbf = float(gamma_cbf)
        self.beta_soft = float(beta_soft)
        self.w_bg_coll = float(w_bg_coll)
        self.w_bg_offroad = float(w_bg_offroad)
        self.w_smooth = float(w_smooth)
        self.bg_alpha_scale = float(bg_alpha_scale)
        self.bg_safe_margin = float(bg_safe_margin)
        self.bg_topk_pairs = int(bg_topk_pairs)
        self.delta_max = float(delta_max)
        self.clamp_val = float(clamp_val)
        self.selector = selector
        self.action_mean = tuple(float(x) for x in action_mean)
        self.action_std = tuple(float(x) for x in action_std)
        self.action_len = int(action_len)
        self.horizon_steps = int(horizon_steps)
        self.sdf_crop_radius = float(sdf_crop_radius)
        self.g_norm_min = float(g_norm_min)
        self.use_three_circle = bool(use_three_circle)
        # P1-1: 1 = refresh passive_trajs & open_idx every guided ODE step; 2/4 = stride; 0 = freeze at first guided step
        self.passive_refresh_stride = int(passive_refresh_stride)
        self.scene_id = scene_id
        self.replan_id = replan_id
        self._replan_seq = 0
        self.diagnostics: list[dict[str, Any]] = []
        self._static_cache: dict[str, Any] = {}
        self._dyn_cache: dict[str, Any] = {}

    def update_scene(
        self,
        sdf: RoadGraphSDF | None,
        corridors: dict[str, Any] | None,
        ego_slot: int,
        scene_id: str | None = None,
        replan_id: int | None = None,
    ) -> None:
        self.sdf = sdf
        self.corridors = corridors
        self.ego_slot = int(ego_slot)
        self._replan_seq += 1
        self.scene_id = scene_id if scene_id is not None else self.scene_id
        self.replan_id = replan_id if replan_id is not None else self._replan_seq
        self._static_cache = {}
        self._dyn_cache = {}

    def reset_diagnostics(self) -> None:
        self.diagnostics = []
        self._static_cache = {}
        self._dyn_cache = {}

    def _rollout_subset(self, u_sub: torch.Tensor, states_sub: torch.Tensor, max_steps: int | None = None) -> torch.Tensor:
        """Roll out ONLY a slice of agents/actions (up to horizon_steps) deterministically."""
        if max_steps is not None:
            n_act = min(u_sub.shape[2], (max_steps + self.action_len - 1) // self.action_len)
            u_sub = u_sub[:, :, :n_act, :]
        mean = u_sub.new_tensor(self.action_mean)
        std = u_sub.new_tensor(self.action_std)
        return roll_out(
            states_sub,
            u_sub * std + mean,
            dt=0.1,
            action_len=self.action_len,
            global_frame=True,
            add_noise=False,
        )

    def _raw_corridor_clearances_lead(
        self,
        lead_trajs: torch.Tensor,
        lead_sizes: torch.Tensor,
        corr_trajs: torch.Tensor,
        ego_len: float,
        ego_wid: float,
    ) -> torch.Tensor:
        """P1-3: Compute raw corridor-to-leader surface clearances [M, K*H] ONCE per inner step."""
        H = min(lead_trajs.shape[2], corr_trajs.shape[1], self.horizon_steps)
        bg_xy = lead_trajs[0, :, :H, :2]
        bg_yaw = lead_trajs[0, :, :H, 2]
        bg_len = lead_sizes[0, :, 0:1].expand(-1, H)
        bg_wid = lead_sizes[0, :, 1:2].expand(-1, H)

        M = corr_trajs.shape[0]
        c_xy = corr_trajs[:, :H, :2]
        c_yaw = corr_trajs[:, :H, 2]

        if self.use_three_circle:
            d_clr = pairwise_three_circle_clearance(
                c_xy[:, None, :, :], c_yaw[:, None, :], ego_len, ego_wid,
                bg_xy[None, :, :, :], bg_yaw[None, :, :], bg_len[None, :, :], bg_wid[None, :, :],
                eps=1e-4,
            )
        else:
            diff = c_xy[:, None, :, :] - bg_xy[None, :, :, :]
            d_clr = torch.sqrt((diff * diff).sum(dim=-1) + 1e-4) - 0.5 * (ego_len + bg_len[None, :, :])
        return d_clr.reshape(M, -1)

    def _corridor_clearances_lead(
        self,
        lead_trajs: torch.Tensor,
        lead_sizes: torch.Tensor,
        corr_trajs: torch.Tensor,
        ego_len: float,
        ego_wid: float,
        kappa: float,
    ) -> torch.Tensor:
        """Return density-unbiased smooth minimum clearance [M] between corridors and leader trajectories."""
        d_raw = self._raw_corridor_clearances_lead(lead_trajs, lead_sizes, corr_trajs, ego_len, ego_wid)
        return boltzmann_softmin(d_raw, kappa=kappa, dim=-1)

    def _plausibility_cost_lead(
        self,
        u_lead: torch.Tensor,
        lead_trajs: torch.Tensor,
        lead_sizes: torch.Tensor,
        passive_trajs: torch.Tensor | None,
        passive_sizes: torch.Tensor | None,
        local_sdf: RoadGraphSDF | None,
        ego_z: float,
        init_offroad: torch.Tensor | None,
        alpha_eff: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """P0-1 + Step 5.5: Two-stage risk aggregation with alpha-adaptive bg safety scaling.

        Adaptive scaling `w_eff = w_base * max(1.0, bg_alpha_scale * alpha_eff)` keeps background
        collision & curb protection proportional to adversarial pressure at high alpha (5..10).
        """
        H = min(lead_trajs.shape[2], self.horizon_steps)
        cost = u_lead.new_tensor(0.0)
        lead_xy = lead_trajs[0, :, :H, :2]
        lead_yaw = lead_trajs[0, :, :H, 2]
        lead_len = lead_sizes[0, :, 0:1].expand(-1, H)
        lead_wid = lead_sizes[0, :, 1:2].expand(-1, H)
        K = lead_xy.shape[0]

        bg_scale = max(1.0, self.bg_alpha_scale * float(alpha_eff)) if self.bg_alpha_scale > 0.0 else 1.0
        w_bg_coll_eff = self.w_bg_coll * bg_scale
        w_bg_offroad_eff = self.w_bg_offroad * bg_scale

        min_bg_clr_m = float('inf')
        max_bg_offroad_m = 0.0
        sdf_ooc = False
        worst_pair_kind = 'none'

        if w_bg_coll_eff > 0.0:
            pair_penalties: list[torch.Tensor] = []
            if passive_trajs is not None and passive_trajs.shape[1] > 0:
                ob_xy = passive_trajs[0, :, :H, :2]
                ob_yaw = passive_trajs[0, :, :H, 2]
                ob_len = passive_sizes[0, :, 0:1].expand(-1, H)
                ob_wid = passive_sizes[0, :, 1:2].expand(-1, H)
                d_lo = pairwise_three_circle_clearance(
                    lead_xy[:, None, :, :], lead_yaw[:, None, :], lead_len[:, None, :], lead_wid[:, None, :],
                    ob_xy[None, :, :, :], ob_yaw[None, :, :], ob_len[None, :, :], ob_wid[None, :, :],
                    eps=1e-4,
                )  # [K, P, H]
                cur_min = float(d_lo.detach().amin().item())
                if cur_min < min_bg_clr_m:
                    min_bg_clr_m = cur_min
                    worst_pair_kind = 'leader_passive'
                # Stage 1: time-axis Boltzmann softmin -> worst moment clearance per pair [K, P]
                d_pair_lo = boltzmann_softmin(d_lo, kappa=6.0, dim=-1)
                pen_lo = F.softplus(6.0 * (self.bg_safe_margin - d_pair_lo)) / 6.0
                pair_penalties.append(pen_lo.reshape(-1))

            if K > 1:
                d_ll = pairwise_three_circle_clearance(
                    lead_xy[:, None, :, :], lead_yaw[:, None, :], lead_len[:, None, :], lead_wid[:, None, :],
                    lead_xy[None, :, :, :], lead_yaw[None, :, :], lead_len[None, :, :], lead_wid[None, :, :],
                    eps=1e-4,
                )  # [K, K, H]
                eye = torch.eye(K, device=u_lead.device, dtype=torch.bool)
                d_ll_pairs = d_ll[~eye]  # [K*(K-1), H]
                cur_min_ll = float(d_ll_pairs.detach().amin().item())
                if cur_min_ll < min_bg_clr_m:
                    min_bg_clr_m = cur_min_ll
                    worst_pair_kind = 'leader_leader'
                d_pair_ll = boltzmann_softmin(d_ll_pairs, kappa=6.0, dim=-1)
                pen_ll = F.softplus(6.0 * (self.bg_safe_margin - d_pair_ll)) / 6.0
                pair_penalties.append(pen_ll.reshape(-1))

            if pair_penalties:
                all_pen = torch.cat(pair_penalties, dim=0)
                k_top = min(max(1, self.bg_topk_pairs), int(all_pen.numel()))
                top_pen = torch.topk(all_pen, k=k_top, dim=0).values
                # Stage 2: risk-concentrated Boltzmann softmax + top-k mean (zero dilution!)
                coll_agg = boltzmann_softmax(top_pen, beta=4.0, dim=0) + 0.25 * top_pen.mean()
                cost = cost + w_bg_coll_eff * coll_agg

        if w_bg_offroad_eff > 0.0 and local_sdf is not None and local_sdf.num_edges > 0:
            sd_lead, sdf_ooc = local_sdf.signed_distance_bboxes_checked(
                lead_xy, lead_yaw, lead_len, lead_wid, z=ego_z
            )
            excess = (
                F.relu(sd_lead - init_offroad[:, None].clamp_min(0.0))
                if init_offroad is not None
                else F.relu(sd_lead)
            )  # [K, H]
            max_bg_offroad_m = float(excess.detach().amax().item())
            # Stage 1: smooth max across time per leader -> Stage 2: aggregate across leaders
            per_lead_ex = boltzmann_softmax(excess, beta=8.0, dim=-1)  # [K]
            offroad_agg = boltzmann_softmax(per_lead_ex, beta=4.0, dim=0) + 0.5 * per_lead_ex.mean()
            cost = cost + w_bg_offroad_eff * offroad_agg

        if self.w_smooth > 0.0 and u_lead.shape[2] > 1:
            diff_u = u_lead[:, :, 1:, :] - u_lead[:, :, :-1, :]
            cost = cost + self.w_smooth * (diff_u * diff_u).mean()

        info = {
            'min_bg_clr_m': 50.0 if not np.isfinite(min_bg_clr_m) else float(min_bg_clr_m),
            'max_bg_offroad_m': float(max_bg_offroad_m),
            'worst_pair_kind': worst_pair_kind,
            'sdf_out_of_crop': bool(sdf_ooc),
            'w_bg_coll_eff': float(w_bg_coll_eff),
            'w_bg_offroad_eff': float(w_bg_offroad_eff),
        }
        return cost, info

    def _compute_passive_and_open(
        self,
        base: torch.Tensor,
        current_states: torch.Tensor,
        agent_sizes: torch.Tensor,
        passive_bg: torch.Tensor,
        corr_trajs: torch.Tensor,
        valid_idx: torch.Tensor,
        corridor_infeasible: bool,
        fallback_idx: int,
        ego_len: float,
        ego_wid: float,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Roll out passive vehicles from current `base` and screen passive-blocked corridors."""
        device = base.device
        with torch.no_grad():
            if passive_bg.numel() > 0:
                passive_trajs = self._rollout_subset(
                    base[:, passive_bg], current_states[:, passive_bg], self.horizon_steps
                )
                passive_sizes = agent_sizes[:, passive_bg]
            else:
                passive_trajs, passive_sizes = None, None

            if corridor_infeasible:
                # P0-2: Do NOT promote fallback_idx into valid_mask; keep explicit emergency target only
                open_idx = torch.tensor([fallback_idx], device=device, dtype=torch.long)
            elif passive_trajs is not None and valid_idx.numel() > 1:
                H_chk = min(passive_trajs.shape[2], corr_trajs.shape[1], self.horizon_steps)
                pb_xy = passive_trajs[0, :, :H_chk, :2]
                pb_yaw = passive_trajs[0, :, :H_chk, 2]
                pb_len = passive_sizes[0, :, 0:1].expand(-1, H_chk)
                pb_wid = passive_sizes[0, :, 1:2].expand(-1, H_chk)
                vc_xy = corr_trajs[valid_idx, :H_chk, :2]
                vc_yaw = corr_trajs[valid_idx, :H_chk, 2]
                d_pass = pairwise_three_circle_clearance(
                    vc_xy[:, None, :, :], vc_yaw[:, None, :], ego_len, ego_wid,
                    pb_xy[None, :, :, :], pb_yaw[None, :, :], pb_len[None, :, :], pb_wid[None, :, :],
                    eps=1e-4,
                ).amin(dim=(-2, -1))
                open_sub = valid_idx[d_pass > 0.1]
                open_idx = (
                    open_sub
                    if open_sub.numel() > 0
                    else valid_idx[torch.topk(d_pass, k=min(2, int(valid_idx.numel()))).indices]
                )
            else:
                open_idx = valid_idx
        return passive_trajs, passive_sizes, open_idx

    def __call__(
        self,
        u_tau: torch.Tensor,
        tau: torch.Tensor,
        u_hat_1: torch.Tensor,
        context: dict[str, torch.Tensor],
        step_idx: int = 0,
    ) -> torch.Tensor:
        """Run K-step proximal Stackelberg + closed-form DT-CBF projection with residual verification."""
        base = u_hat_1.detach()
        device = base.device
        if base.is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        A = base.shape[1]
        n_act_h = min(base.shape[2], (self.horizon_steps + self.action_len - 1) // self.action_len)
        current_states = context['agents'][:, :A, -1]
        agent_sizes = current_states[..., 5:7].clamp(min=0.4)

        # P1-1: Static geometry cache keyed by explicit (scene_id, replan_id, context_id)
        static_key = (self.scene_id, self.replan_id, id(context))
        if self._static_cache.get('static_key') != static_key:
            ego_xy0 = current_states[0, self.ego_slot, :2]
            ego_v0 = float(torch.linalg.vector_norm(current_states[0, self.ego_slot, 3:5]).item())

            if isinstance(self.corridors, dict) and 'trajs' in self.corridors:
                corr_trajs = torch.as_tensor(self.corridors['trajs'], device=device, dtype=torch.float32)
                corr_valid = torch.as_tensor(self.corridors['valid_mask'], device=device, dtype=torch.bool)
                nom_idx = int(self.corridors.get('nominal_idx', 0))
                ego_len, ego_wid = self.corridors.get('ego_size', (
                    float(agent_sizes[0, self.ego_slot, 0].item()),
                    float(agent_sizes[0, self.ego_slot, 1].item()),
                ))
                ego_z = float(self.corridors.get('ego_z', 0.0))
                corridor_infeasible = bool(
                    self.corridors.get('corridor_infeasible', not bool(corr_valid.any()))
                )
                fallback_idx = self.corridors.get('fallback_idx')
                if fallback_idx is None:
                    fallback_idx = nom_idx
                fallback_idx = int(fallback_idx)
                fallback_violation = float(self.corridors.get('fallback_violation', 0.0))
            else:
                with torch.no_grad():
                    ego_roll = self._rollout_subset(
                        base[:, self.ego_slot:self.ego_slot + 1],
                        current_states[:, self.ego_slot:self.ego_slot + 1],
                        self.horizon_steps,
                    )[0, 0, :, :3]
                corr_trajs = ego_roll.unsqueeze(0)
                corr_valid = torch.ones(1, dtype=torch.bool, device=device)
                nom_idx = 0
                ego_len = float(agent_sizes[0, self.ego_slot, 0].item())
                ego_wid = float(agent_sizes[0, self.ego_slot, 1].item())
                ego_z = 0.0
                corridor_infeasible = False
                fallback_idx = 0
                fallback_violation = 0.0

            valid_idx = torch.nonzero(corr_valid, as_tuple=False).reshape(-1)
            n_valid_corridors = int(valid_idx.numel())
            if n_valid_corridors == 0:
                corridor_infeasible = True

            # Step 5.6 P0: Select forward corridor-conflicting leaders using valid corridors (or fallback)
            sel_corr = corr_trajs[valid_idx] if n_valid_corridors > 0 else corr_trajs[fallback_idx:fallback_idx + 1]
            leaders = select_leader_agents(
                context, ego_slot=self.ego_slot, selector=self.selector, k_ag=self.k_ag,
                agents_len=A, corr_trajs=sel_corr,
            ).to(device)

            # P1-6: Dynamic speed-adaptive SDF crop radius with parent fallback
            dyn_radius = RoadGraphSDF.recommended_crop_radius(
                max(ego_v0, 15.0),
                horizon_s=self.horizon_steps * 0.1,
                length=ego_len,
                margin_m=25.0,
                min_radius=self.sdf_crop_radius,
            )
            local_sdf = None
            if self.sdf is not None and self.sdf.num_edges > 0:
                self.sdf.to(device)
                local_sdf = self.sdf.crop_local(ego_xy0, radius=dyn_radius)

            valid_all = current_states[0, :, :5].ne(0).any(dim=-1)
            near_mask = valid_all & (torch.linalg.vector_norm(current_states[0, :, :2] - ego_xy0, dim=-1) <= 35.0)
            near_mask[self.ego_slot] = False
            passive_mask = near_mask.clone()
            if leaders.numel() > 0:
                passive_mask[leaders] = False
            passive_bg = torch.nonzero(passive_mask, as_tuple=False).reshape(-1)

            with torch.no_grad():
                if leaders.numel() > 0 and local_sdf is not None and local_sdf.num_edges > 0:
                    init_offroad, _ = local_sdf.signed_distance_bboxes_checked(
                        current_states[0, leaders, :2], current_states[0, leaders, 2],
                        agent_sizes[0, leaders, 0], agent_sizes[0, leaders, 1], z=ego_z,
                    )
                else:
                    init_offroad = None

            self._static_cache = {
                'static_key': static_key,
                'leaders': leaders,
                'corr_trajs': corr_trajs,
                'valid_idx': valid_idx,
                'n_valid_corridors': n_valid_corridors,
                'corridor_infeasible': corridor_infeasible,
                'fallback_idx': fallback_idx,
                'fallback_violation': fallback_violation,
                'nom_idx': nom_idx,
                'ego_len': ego_len,
                'ego_wid': ego_wid,
                'ego_z': ego_z,
                'local_sdf': local_sdf,
                'passive_bg': passive_bg,
                'init_offroad': init_offroad,
                'first_step_idx': int(step_idx),
            }
            self._dyn_cache = {}

        c = self._static_cache
        leaders = c['leaders']
        corridor_infeasible = c['corridor_infeasible']
        fallback_idx = c['fallback_idx']
        fallback_violation = c['fallback_violation']
        n_valid_corridors = c['n_valid_corridors']

        if leaders.numel() == 0:
            if base.is_cuda:
                torch.cuda.synchronize(device)
            self.diagnostics.append({
                'step_idx': int(step_idx),
                'leader_ids': [],
                'n_valid_corridors': n_valid_corridors,
                'corridor_infeasible': corridor_infeasible,
                'fallback_used': corridor_infeasible,
                'fallback_violation': fallback_violation,
                'h_before': 0.0, 'h_after': 0.0, 'c_nom_before': 0.0, 'c_nom_after': 0.0,
                'lin_resid_before': 0.0, 'lin_resid_proj': 0.0, 'lin_resid_after': 0.0,
                'clip_active': False, 'g_h_norm': 0.0, 'proj_active': False, 'proj_active_steps': 0,
                'proj_feasible_after_clip': True, 'proj_infeasible': False,
                'min_bg_clr_m': 50.0, 'max_bg_offroad_m': 0.0, 'sdf_out_of_crop': False,
                'passive_refreshed': False, 'passive_refresh_stride': self.passive_refresh_stride,
                'guided_delta_m': 0.0, 'guidance_ms': (time.perf_counter() - t0) * 1000.0,
            })
            return base

        # P1-1: Refresh passive_trajs & open_idx dynamically according to passive_refresh_stride
        rel_step = int(step_idx) - int(c['first_step_idx'])
        need_refresh = (
            ('open_idx' not in self._dyn_cache)
            or (self.passive_refresh_stride > 0 and (rel_step % self.passive_refresh_stride == 0))
        )
        if need_refresh:
            passive_trajs, passive_sizes, open_idx = self._compute_passive_and_open(
                base, current_states, agent_sizes, c['passive_bg'], c['corr_trajs'],
                c['valid_idx'], corridor_infeasible, fallback_idx, c['ego_len'], c['ego_wid'],
            )
            self._dyn_cache = {
                'passive_trajs': passive_trajs,
                'passive_sizes': passive_sizes,
                'open_idx': open_idx,
                'last_refresh_step': int(step_idx),
            }

        passive_trajs = self._dyn_cache['passive_trajs']
        passive_sizes = self._dyn_cache['passive_sizes']
        open_idx = self._dyn_cache['open_idx']
        corr_trajs, nom_idx = c['corr_trajs'], c['nom_idx']
        ego_len, ego_wid, ego_z = c['ego_len'], c['ego_wid'], c['ego_z']
        local_sdf, init_offroad = c['local_sdf'], c['init_offroad']

        lead_states = current_states[:, leaders]
        lead_sizes = agent_sizes[:, leaders]
        base_lead = base[:, leaders, :n_act_h, :].detach()

        with torch.no_grad():
            base_lead_trajs = self._rollout_subset(base_lead, lead_states, self.horizon_steps)
            c_all_0 = self._corridor_clearances_lead(base_lead_trajs, lead_sizes, corr_trajs, ego_len, ego_wid, self.kappa_cbf)
            h_0 = boltzmann_softmax(c_all_0[open_idx], beta=self.beta_cbf, dim=-1) - self.d_safe
            h_before = float(h_0.item())
            c_nom_before = float(c_all_0[nom_idx].item())

        # P0-2: When no valid corridor exists, zero out adversarial pressure & only run emergency protective CBF
        alpha_eff = 0.0 if corridor_infeasible else self.alpha

        # Step 5.6 P0: Strict zero-intervention early exit in safe region when alpha_eff == 0 (pure protective mode!)
        if alpha_eff <= 0.0 and (not corridor_infeasible) and h_before >= 0.0:
            if base.is_cuda:
                torch.cuda.synchronize(device)
            self.diagnostics.append({
                'step_idx': int(step_idx),
                'leader_ids': leaders.detach().cpu().tolist(),
                'n_valid_corridors': n_valid_corridors,
                'corridor_infeasible': False,
                'fallback_used': False,
                'fallback_violation': 0.0,
                'early_exit_safe': True,
                'h_before': h_before,
                'h_after': h_before,
                'c_nom_before': c_nom_before,
                'c_nom_after': c_nom_before,
                'lin_resid_before': float(self.gamma_cbf * h_before),
                'lin_resid_proj': float(self.gamma_cbf * h_before),
                'lin_resid_after': float(self.gamma_cbf * h_before),
                'clip_active': False,
                'g_h_norm': 0.0,
                'proj_active': False,
                'proj_active_steps': 0,
                'proj_feasible_after_clip': True,
                'proj_infeasible': False,
                'min_bg_clr_m': 50.0,
                'max_bg_offroad_m': 0.0,
                'sdf_out_of_crop': False,
                'passive_refreshed': need_refresh,
                'passive_refresh_stride': self.passive_refresh_stride,
                'guided_delta_m': 0.0,
                'guidance_ms': (time.perf_counter() - t0) * 1000.0,
            })
            return base

        out_lead = base_lead.clone()
        proj_active_steps = 0
        proj_infeasible_steps = 0
        any_clip_active = False
        last_lin_before = 0.0
        last_lin_proj = 0.0
        last_lin_after = 0.0
        last_g_norm = 0.0
        last_plaus_info: dict[str, Any] = {
            'min_bg_clr_m': 50.0, 'max_bg_offroad_m': 0.0, 'worst_pair_kind': 'none', 'sdf_out_of_crop': False
        }

        for _ in range(self.inner_steps):
            u_tmp = out_lead.detach().requires_grad_(True)
            lead_trajs = self._rollout_subset(u_tmp, lead_states, self.horizon_steps)

            # P1-3: Single shared raw clearance tensor + autograd graph for BOTH kappa_adv & kappa_cbf
            d_raw = self._raw_corridor_clearances_lead(lead_trajs, lead_sizes, corr_trajs, ego_len, ego_wid)
            c_adv_all = boltzmann_softmin(d_raw, kappa=self.kappa_adv, dim=-1)
            c_cbf_all = boltzmann_softmin(d_raw, kappa=self.kappa_cbf, dim=-1)
            c_nom_adv = c_adv_all[nom_idx]
            c_open_adv = c_adv_all[open_idx]
            c_open_cbf = c_cbf_all[open_idx]

            h_val = boltzmann_softmax(c_open_cbf, beta=self.beta_cbf, dim=-1) - self.d_safe
            j_plaus, last_plaus_info = self._plausibility_cost_lead(
                u_tmp, lead_trajs, lead_sizes, passive_trajs, passive_sizes, local_sdf, ego_z, init_offroad,
                alpha_eff=alpha_eff,
            )

            nom_press = F.softplus(c_nom_adv - self.d_target)
            prune_term = boltzmann_softmax(c_open_adv, beta=self.beta_resp, dim=-1)

            if self.mode == 'hard_coll':
                objective = alpha_eff * nom_press + j_plaus
            elif self.mode == 'soft_penalty':
                j_stack = alpha_eff * (nom_press + self.lambda_prune * prune_term) + j_plaus
                objective = j_stack + self.beta_soft * F.softplus(-h_val)
            else:
                objective = alpha_eff * (nom_press + self.lambda_prune * prune_term) + j_plaus

            use_cbf = self.mode in ('cosolv_cbf', 'single_feas')
            g_obj = torch.autograd.grad(objective, u_tmp, retain_graph=use_cbf, allow_unused=True)[0]
            g_obj = torch.zeros_like(u_tmp) if g_obj is None else g_obj
            du_raw = -self.eta * g_obj - self.eta * self.rho * (u_tmp.detach() - base_lead)

            if use_cbf:
                g_h = torch.autograd.grad(h_val, u_tmp, retain_graph=False, allow_unused=True)[0]
                g_h = torch.zeros_like(u_tmp) if g_h is None else g_h
                g_norm = float(torch.linalg.vector_norm(g_h).item())
                h_scalar = h_val.detach()
                lin_before = float(((g_h * du_raw).sum() + self.gamma_cbf * h_scalar).item())
                last_g_norm = g_norm
                last_lin_before = lin_before

                if g_norm > self.g_norm_min and lin_before < 0.0:
                    viol = (-lin_before) / (g_norm * g_norm)
                    du = du_raw + viol * g_h
                    proj_active_steps += 1
                else:
                    du = du_raw
                last_lin_proj = float(((g_h * du).sum() + self.gamma_cbf * h_scalar).item())
            else:
                g_h = None
                h_scalar = h_val.detach()
                du = du_raw

            du_norm = torch.linalg.vector_norm(du.reshape(du.shape[0], -1), dim=-1).clamp_min(1e-9)
            scale = torch.minimum(du.new_tensor(self.delta_max) / du_norm, du.new_ones(du_norm.shape))
            unclamped = u_tmp.detach() + du * scale[:, None, None, None]
            cand = unclamped.clamp(-self.clamp_val, self.clamp_val)
            clip_now = bool((scale < 1.0 - 1e-6).any().item() or (unclamped.abs() > self.clamp_val + 1e-6).any().item())
            any_clip_active = any_clip_active or clip_now

            if use_cbf and g_h is not None and last_g_norm > self.g_norm_min:
                du_eff = cand - u_tmp.detach()
                lin_after = float(((g_h * du_eff).sum() + self.gamma_cbf * h_scalar).item())
                if lin_after < -1e-4:
                    free = ((cand < self.clamp_val - 1e-5) & (g_h > 0)) | ((cand > -self.clamp_val + 1e-5) & (g_h < 0))
                    g_free = g_h * free.to(g_h.dtype)
                    gf_norm = float(torch.linalg.vector_norm(g_free).item())
                    if gf_norm > self.g_norm_min:
                        step_fix = (-lin_after) / (gf_norm * gf_norm)
                        cand2 = (cand + step_fix * g_free).clamp(-self.clamp_val, self.clamp_val)
                        du_eff2 = cand2 - u_tmp.detach()
                        n2 = float(torch.linalg.vector_norm(du_eff2).item())
                        if n2 > 1.5 * self.delta_max:
                            cand2 = (u_tmp.detach() + du_eff2 * (1.5 * self.delta_max / n2)).clamp(-self.clamp_val, self.clamp_val)
                        cand = cand2
                        du_eff = cand - u_tmp.detach()
                        lin_after = float(((g_h * du_eff).sum() + self.gamma_cbf * h_scalar).item())
                last_lin_after = lin_after
                # P2-2: Strict residual failure bucket whenever post-clipping halfspace is violated
                if lin_after < -1e-3:
                    proj_infeasible_steps += 1
            out_lead = cand

        out = base.clone()
        out[:, leaders, :n_act_h, :] = out_lead

        with torch.no_grad():
            final_lead_trajs = self._rollout_subset(out_lead, lead_states, self.horizon_steps)
            c_all_f = self._corridor_clearances_lead(final_lead_trajs, lead_sizes, corr_trajs, ego_len, ego_wid, self.kappa_cbf)
            h_f = boltzmann_softmax(c_all_f[open_idx], beta=self.beta_cbf, dim=-1) - self.d_safe
            H = min(final_lead_trajs.shape[2], self.horizon_steps)
            delta_xy = final_lead_trajs[0, :, :H, :2] - base_lead_trajs[0, :, :H, :2]
            guided_delta_m = float(torch.linalg.vector_norm(delta_xy, dim=-1).mean().item())

        if base.is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.diagnostics.append({
            'step_idx': int(step_idx),
            'leader_ids': leaders.detach().cpu().tolist(),
            'n_valid_corridors': n_valid_corridors,
            'corridor_infeasible': corridor_infeasible,
            'fallback_used': corridor_infeasible,
            'fallback_violation': fallback_violation,
            'h_before': h_before,
            'h_after': float(h_f.item()),
            'c_nom_before': c_nom_before,
            'c_nom_after': float(c_all_f[nom_idx].item()),
            'lin_resid_before': last_lin_before,
            'lin_resid_proj': last_lin_proj,
            'lin_resid_after': last_lin_after,
            'clip_active': any_clip_active,
            'g_h_norm': last_g_norm,
            'proj_active': proj_active_steps > 0,
            'proj_active_steps': proj_active_steps,
            'proj_feasible_after_clip': proj_infeasible_steps == 0,
            'proj_infeasible': proj_infeasible_steps > 0,
            'min_bg_clr_m': last_plaus_info['min_bg_clr_m'],
            'max_bg_offroad_m': last_plaus_info['max_bg_offroad_m'],
            'sdf_out_of_crop': last_plaus_info['sdf_out_of_crop'],
            'passive_refreshed': need_refresh,
            'passive_refresh_stride': self.passive_refresh_stride,
            'guided_delta_m': guided_delta_m,
            'guidance_ms': elapsed_ms,
        })
        return out
