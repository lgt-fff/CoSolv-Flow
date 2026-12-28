"""Independent 10Hz closed-loop Frenet-sampling MPC Oracle with strictly nested grids & 4-way taxonomy.

Strictly decoupled from VBD / CoSolvFlow weights and gradients:
  - Nested candidate grids: S_40 ⊂ S_80 ⊂ S_120 ⊂ S_200 (identical endpoints & lateral horizons).
  - Transparent constraint accounting: strict_safe_count, used_relax, used_fallback, kin_violated.
  - Native 5D Waymax StateDynamics action [x, y, yaw, vel_x, vel_y].
  - Honest outcome labels: SOLVED, FAIL_TIMEOUT, FAIL_ORACLE_UNSOLVABLE, FAIL_BG_VIOLATION, FAIL_EGO_ERROR.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

try:
    import jax.numpy as jnp
    from waymax import datatypes
    from waymax.agents import actor_core
except Exception:
    jnp = None
    datatypes = None
    actor_core = None

from .geometry import (
    LocalFrenetFrame,
    RoadGraphSDF,
    extract_sdc_state,
    pairwise_three_circle_clearance,
)


# Master 200-candidate grid: 2 lateral horizons x 10 lateral offsets x 10 accelerations = 200.
# Subsets are strictly nested: S_40 ⊂ S_80 ⊂ S_120 ⊂ S_200!
_MASTER_T_LAT: tuple[float, ...] = (1.5, 2.5)
_MASTER_D_FIXED: tuple[float, ...] = (-3.6, -2.7, -1.8, -0.9, 0.0, 0.9, 1.8, 2.7, 3.6)  # + d0 at slot 9
_MASTER_A: tuple[float, ...] = (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)

_NESTED_SUBSETS: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
    40:  ((0, 4, 8, 9),                (0, 2, 4, 6, 9)),
    80:  ((0, 2, 4, 8, 9),             (0, 1, 2, 4, 5, 6, 8, 9)),
    120: ((0, 2, 4, 6, 8, 9),          (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
    200: ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
}


def _wrap_angle_np(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _quintic_profile(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


class FrenetMPCOracle:
    """Deterministic 10Hz Frenet-sampling safety planner with nested grids & transparent constraint logs."""

    def __init__(
        self,
        frame: LocalFrenetFrame | None = None,
        sdf: RoadGraphSDF | None = None,
        num_candidates: int = 120,
        dt: float = 0.1,
        horizon_s: float = 3.0,
        a_min: float = -6.0,
        a_max: float = 3.0,
        a_lat_max: float = 4.5,
        jerk_max: float = 10.0,
        clearance_margin_m: float = 0.25,
        bg_radius_m: float = 60.0,
        desired_speed_floor: float = 10.0,
    ):
        if num_candidates not in _NESTED_SUBSETS:
            raise ValueError(f'num_candidates must be one of {sorted(_NESTED_SUBSETS)}, got {num_candidates}')
        self.frame = frame
        self.sdf = sdf
        self.num_candidates = int(num_candidates)
        self.dt = float(dt)
        self.horizon_s = float(horizon_s)
        self.a_min = float(a_min)
        self.a_max = float(a_max)
        self.a_lat_max = float(a_lat_max)
        self.jerk_max = float(jerk_max)
        self.clearance_margin_m = float(clearance_margin_m)
        self.bg_radius_m = float(bg_radius_m)
        self.desired_speed_floor = float(desired_speed_floor)
        self._prev_accel: float | None = None
        self.last_diagnostics: dict[str, Any] = {
            'strict_safe_count': 0,
            'safe_candidate_count': 0,
            'strict_kin_count': 0,
            'oracle_step_ms': 0.0,
            'min_clearance_m': float('inf'),
            'max_signed_dist_m': 0.0,
            'chosen_accel': 0.0,
            'chosen_d_target': 0.0,
            'used_relax': False,
            'used_fallback': False,
            'kin_violated': False,
        }

    def reset(self, frame: LocalFrenetFrame | None = None, sdf: RoadGraphSDF | None = None) -> None:
        if frame is not None:
            self.frame = frame
        if sdf is not None:
            self.sdf = sdf
        self._prev_accel = None

    def get_candidate_keys(self, d0: float) -> set[tuple[float, float, float]]:
        """Return exact (t_lat, d_target, accel) keys for nestedness verification."""
        d_idx, a_idx = _NESTED_SUBSETS[self.num_candidates]
        d_full = _MASTER_D_FIXED + (round(float(d0), 6),)
        return {
            (t_lat, d_full[di], _MASTER_A[ai])
            for t_lat in _MASTER_T_LAT
            for di in d_idx
            for ai in a_idx
        }

    def _extract_background(self, state: Any, ego_idx: int, ego_xy: np.ndarray) -> np.ndarray:
        """Return valid nearby non-ego agents as [B, 7]: (x, y, yaw, vx, vy, length, width)."""
        traj = getattr(state, 'current_sim_trajectory', state)
        x = np.asarray(getattr(traj, 'x', []), dtype=np.float64).reshape(-1)
        n = len(x)
        if n <= 1:
            return np.empty((0, 7), dtype=np.float64)
        y = np.asarray(getattr(traj, 'y', np.zeros(n)), dtype=np.float64).reshape(-1)
        yaw = np.asarray(getattr(traj, 'yaw', np.zeros(n)), dtype=np.float64).reshape(-1)
        vx = np.asarray(getattr(traj, 'vel_x', np.zeros(n)), dtype=np.float64).reshape(-1)
        vy = np.asarray(getattr(traj, 'vel_y', np.zeros(n)), dtype=np.float64).reshape(-1)
        length = np.asarray(getattr(traj, 'length', np.full(n, 4.5)), dtype=np.float64).reshape(-1)
        width = np.asarray(getattr(traj, 'width', np.full(n, 1.8)), dtype=np.float64).reshape(-1)
        valid = np.asarray(getattr(traj, 'valid', np.ones(n, dtype=bool)), dtype=bool).reshape(-1)

        mask = valid.copy()
        if 0 <= ego_idx < n:
            mask[ego_idx] = False
        dists = np.hypot(x - ego_xy[0], y - ego_xy[1])
        mask &= (dists <= self.bg_radius_m) & np.isfinite(x) & np.isfinite(y)
        if not mask.any():
            return np.empty((0, 7), dtype=np.float64)
        return np.stack((
            x[mask], y[mask], yaw[mask], vx[mask], vy[mask],
            np.maximum(length[mask], 0.4), np.maximum(width[mask], 0.4),
        ), axis=-1)

    def _sample_candidates(
        self,
        s0: float,
        d0: float,
        v0: float,
        frame: LocalFrenetFrame,
        H: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_idx, a_idx = _NESTED_SUBSETS[self.num_candidates]
        d_full = list(_MASTER_D_FIXED) + [float(d0)]
        d_grid = [d_full[i] for i in d_idx]
        a_grid = [_MASTER_A[i] for i in a_idx]

        t = np.arange(1, H + 1, dtype=np.float64) * self.dt
        v_max = max(v0 + 8.0, 25.0)

        s_by_a = np.empty((len(a_grid), H), dtype=np.float64)
        v_by_a = np.empty((len(a_grid), H), dtype=np.float64)
        for ia, a in enumerate(a_grid):
            v_cur = v0
            s_cur = s0
            for k in range(H):
                v_next = float(np.clip(v_cur + a * self.dt, 0.0, v_max))
                s_cur += 0.5 * (v_cur + v_next) * self.dt
                s_by_a[ia, k] = s_cur
                v_by_a[ia, k] = v_next
                v_cur = v_next

        s_list, v_list, d_list, a_list, dtarg_list = [], [], [], [], []
        for t_lat in _MASTER_T_LAT:
            q = _quintic_profile(t / max(t_lat, self.dt))
            for d_targ in d_grid:
                d_prof = d0 + (d_targ - d0) * q
                for ia, a in enumerate(a_grid):
                    if v_by_a[ia, 0] < 0.2 and abs(d_targ - d0) > 1e-3:
                        d_use = np.full(H, d0, dtype=np.float64)
                    else:
                        d_use = d_prof
                    s_list.append(s_by_a[ia])
                    v_list.append(v_by_a[ia])
                    d_list.append(d_use)
                    a_list.append(a)
                    dtarg_list.append(d_targ)

        s_traj = np.stack(s_list, axis=0)
        speeds = np.stack(v_list, axis=0)
        d_traj = np.stack(d_list, axis=0)
        accels = np.asarray(a_list, dtype=np.float64)
        d_targets = np.asarray(dtarg_list, dtype=np.float64)

        world_xyy = frame.frenet_to_world(s_traj, d_traj)
        dxy = np.diff(world_xyy[:, :, :2], axis=1, prepend=world_xyy[:, :1, :2])
        moving = np.hypot(dxy[:, :, 0], dxy[:, :, 1]) > 1e-3
        path_yaw = np.arctan2(dxy[:, :, 1], dxy[:, :, 0])
        world_xyy[:, 1:, 2] = np.where(moving[:, 1:], path_yaw[:, 1:], world_xyy[:, 1:, 2])
        return world_xyy, speeds, s_traj, d_traj, accels, d_targets

    def plan(
        self,
        state: Any,
        frame: LocalFrenetFrame | None = None,
        sdf: RoadGraphSDF | None = None,
    ) -> Any:
        t0 = time.perf_counter()
        frame = frame if frame is not None else self.frame
        sdf = sdf if sdf is not None else self.sdf
        if frame is None:
            frame = LocalFrenetFrame.from_state(state)

        ego_idx, x0, y0, yaw0, vx0, vy0, length, width, z0 = extract_sdc_state(state)
        v0 = max(0.0, float(math.hypot(vx0, vy0)))
        ego_xy = np.array([x0, y0], dtype=np.float64)
        sd0 = frame.xy_to_frenet(ego_xy)
        s0, d0 = float(sd0[0]), float(sd0[1])

        H = max(2, int(round(self.horizon_s / self.dt)))
        world_xyy, speeds, s_traj, d_traj, accels, d_targets = self._sample_candidates(s0, d0, v0, frame, H)
        N = world_xyy.shape[0]

        dx0 = world_xyy[:, 0, 0] - x0
        dy0 = world_xyy[:, 0, 1] - y0
        world_xyy[:, 0, 2] = np.where(np.hypot(dx0, dy0) > 0.05, np.arctan2(dy0, dx0), yaw0)

        # 1. Strict kinematic feasibility (recorded transparently — never silently hidden!)
        yaw_prev = np.concatenate((np.full((N, 1), yaw0), world_xyy[:, :-1, 2]), axis=1)
        yaw_rate = _wrap_angle_np(world_xyy[:, :, 2] - yaw_prev) / self.dt
        v_mid = 0.5 * (np.concatenate((np.full((N, 1), v0), speeds[:, :-1]), axis=1) + speeds)
        max_a_lat = np.abs(v_mid * yaw_rate).max(axis=-1)

        v_prev = np.concatenate((np.full((N, 1), v0), speeds[:, :-1]), axis=1)
        a_lon_seq = (speeds - v_prev) / self.dt
        if self._prev_accel is not None:
            jerk_seq = np.abs(np.diff(np.concatenate((np.full((N, 1), self._prev_accel), a_lon_seq), axis=1), axis=1)) / self.dt
        else:
            jerk_seq = np.abs(np.diff(a_lon_seq, axis=1)) / self.dt
        max_jerk = jerk_seq.max(axis=-1) if jerk_seq.shape[1] > 0 else np.zeros(N)

        strict_kin_ok = (
            (accels >= self.a_min - 1e-6)
            & (accels <= self.a_max + 1e-6)
            & (max_a_lat <= self.a_lat_max + 1e-6)
            & (max_jerk <= self.jerk_max + 1e-6)
            & (speeds.min(axis=-1) >= -1e-6)
        )
        # Emergency-brake jerk relaxation (separate explicit tier, always logged as used_relax=True)
        relaxed_kin_ok = (
            (accels >= self.a_min - 1e-6)
            & (accels <= self.a_max + 1e-6)
            & (max_a_lat <= self.a_lat_max + 1.0)
            & (speeds.min(axis=-1) >= -1e-6)
        )

        # 2. Dynamic local cropped road-boundary safety check (P1-6: speed-adaptive crop + full fallback)
        onroad_ok = np.ones(N, dtype=bool)
        max_sd = np.full(N, -10.0, dtype=np.float64)
        sdf_out_of_crop = False
        crop_radius = RoadGraphSDF.recommended_crop_radius(
            v0, horizon_s=self.horizon_s, length=length, margin_m=20.0, min_radius=65.0
        )
        local_sdf = sdf.crop_local(ego_xy.astype(np.float32), radius=crop_radius) if (sdf is not None and sdf.num_edges > 0) else sdf
        if local_sdf is not None and local_sdf.num_edges > 0:
            init_sd_t, ooc_init = local_sdf.signed_distance_bboxes_checked(
                np.array([x0, y0], dtype=np.float32), np.array(yaw0, dtype=np.float32), length, width, z=z0
            )
            init_sd = float(init_sd_t.detach().cpu().item())
            sd_thresh = max(0.0, init_sd + 0.05) if init_sd > 0.0 else 0.0
            sd_all_t, ooc_all = local_sdf.signed_distance_bboxes_checked(
                world_xyy[:, :, :2].astype(np.float32),
                world_xyy[:, :, 2].astype(np.float32),
                length,
                width,
                z=z0,
            )
            sdf_out_of_crop = bool(ooc_init or ooc_all)
            sd_all = sd_all_t.detach().cpu().numpy()
            max_sd = sd_all.max(axis=-1)
            onroad_ok = max_sd <= sd_thresh

        # 3. Constant-velocity background extrapolation + vectorized compact 3-circle clearance
        bg = self._extract_background(state, ego_idx, ego_xy)
        min_clr = np.full(N, 50.0, dtype=np.float64)
        coll_ok = np.ones(N, dtype=bool)
        if len(bg) > 0:
            t_vec = np.arange(1, H + 1, dtype=np.float32) * self.dt
            bg_xy = bg[:, None, 0:2].astype(np.float32) + bg[:, None, 3:5].astype(np.float32) * t_vec[None, :, None]
            bg_yaw = np.broadcast_to(bg[:, None, 2].astype(np.float32), (len(bg), H))
            bg_len = np.broadcast_to(bg[:, None, 5].astype(np.float32), (len(bg), H))
            bg_wid = np.broadcast_to(bg[:, None, 6].astype(np.float32), (len(bg), H))

            dev = local_sdf.device if local_sdf is not None else torch.device('cpu')
            clr = pairwise_three_circle_clearance(
                torch.from_numpy(world_xyy[:, :, :2].astype(np.float32)).to(dev)[:, None, :, :],
                torch.from_numpy(world_xyy[:, :, 2].astype(np.float32)).to(dev)[:, None, :],
                float(length), float(width),
                torch.from_numpy(bg_xy).to(dev)[None, :, :, :],
                torch.from_numpy(bg_yaw.copy()).to(dev)[None, :, :],
                torch.from_numpy(bg_len.copy()).to(dev)[None, :, :],
                torch.from_numpy(bg_wid.copy()).to(dev)[None, :, :],
                eps=1e-4,
            )
            min_clr = clr.amin(dim=(-2, -1)).detach().cpu().numpy().astype(np.float64)
            coll_ok = min_clr > self.clearance_margin_m

        strict_safe_mask = strict_kin_ok & onroad_ok & coll_ok
        relaxed_safe_mask = relaxed_kin_ok & onroad_ok & coll_ok
        strict_safe_count = int(strict_safe_mask.sum())
        relaxed_safe_count = int(relaxed_safe_mask.sum())

        # 4. Balanced safety-first scoring (prevents greedy high-N progress lunges into tight traps)
        v_des = max(v0, self.desired_speed_floor)
        progress = s_traj[:, -1] - s0
        cost = (
            -0.8 * progress
            + 0.12 * (speeds[:, -1] - v_des) ** 2
            + 0.8 * (d_traj ** 2).mean(axis=-1)
            + 0.5 * (d_targets - d0) ** 2
            + 0.25 * (accels ** 2)
            + 0.30 * (max_a_lat ** 2)
            + 4.5 * np.maximum(0.0, 3.0 - min_clr) ** 2
        )

        used_relax = False
        used_fallback = False
        if strict_safe_count > 0:
            idxs = np.flatnonzero(strict_safe_mask)
            best = int(idxs[int(np.argmin(cost[idxs]))])
        elif relaxed_safe_count > 0:
            used_relax = True
            idxs = np.flatnonzero(relaxed_safe_mask)
            best = int(idxs[int(np.argmin(cost[idxs]))])
        else:
            used_fallback = True
            fallback_cost = 60.0 * np.maximum(0.0, max_sd) - 25.0 * np.minimum(min_clr, 2.0) + 0.5 * np.maximum(0.0, accels + 4.5)
            best = int(np.argmin(fallback_cost))

        kin_violated = not bool(strict_kin_ok[best])
        x1 = float(world_xyy[best, 0, 0])
        y1 = float(world_xyy[best, 0, 1])
        yaw1 = float(world_xyy[best, 0, 2])
        v1 = float(speeds[best, 0])
        vx1 = v1 * math.cos(yaw1)
        vy1 = v1 * math.sin(yaw1)
        self._prev_accel = float(accels[best])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_diagnostics = {
            'strict_safe_count': strict_safe_count,
            'safe_candidate_count': strict_safe_count if strict_safe_count > 0 else relaxed_safe_count,
            'strict_kin_count': int(strict_kin_ok.sum()),
            'oracle_step_ms': elapsed_ms,
            'min_clearance_m': float(min_clr[best]),
            'max_signed_dist_m': float(max_sd[best]),
            'chosen_accel': float(accels[best]),
            'chosen_d_target': float(d_targets[best]),
            'used_relax': used_relax,
            'used_fallback': used_fallback,
            'kin_violated': kin_violated,
            'sdf_out_of_crop': sdf_out_of_crop,
        }
        action_5d = np.array([x1, y1, yaw1, vx1, vy1], dtype=np.float32)
        return self._to_actor_output(state, ego_idx, action_5d)

    def _to_actor_output(self, state: Any, ego_idx: int, action_5d: np.ndarray) -> Any:
        if actor_core is None or datatypes is None or jnp is None:
            return {
                'action': action_5d,
                'is_controlled': np.array([ego_idx], dtype=np.int64),
                'diagnostics': self.last_diagnostics,
            }
        meta = getattr(state, 'object_metadata', None)
        n_obj = len(np.asarray(meta.is_valid)) if meta is not None else 1
        data = np.zeros((n_obj, 5), dtype=np.float32)
        data[ego_idx] = action_5d
        valid = np.zeros((n_obj, 1), dtype=bool)
        valid[ego_idx, 0] = True
        act = datatypes.Action(data=jnp.asarray(data), valid=jnp.asarray(valid))
        return actor_core.WaymaxActorOutput(
            action=act,
            actor_state=None,
            is_controlled=jnp.asarray(valid.squeeze(-1)),
        )


def classify_oracle_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """Classify an Oracle closed-loop episode into SOLVED or one of 4 honest failure modes.

    Outcomes:
      - SOLVED
      - FAIL_TIMEOUT
      - FAIL_BG_VIOLATION       (ONLY when the actual colliding / <8m interactive partner violated road/kinematics)
      - FAIL_ORACLE_UNSOLVABLE  (high-density nested Oracle had 0 strict-feasible safe candidates before failure)
      - FAIL_EGO_ERROR          (strict-feasible safe candidates existed yet ego collided or went offroad)
    """
    strict_safe = np.asarray(
        episode.get('strict_safe_count', episode.get('safe_candidate_count', [])), dtype=np.int64
    ).reshape(-1)
    used_relax = np.asarray(episode.get('used_relax', []), dtype=bool).reshape(-1)
    used_fallback = np.asarray(episode.get('used_fallback', []), dtype=bool).reshape(-1)
    kin_viol = np.asarray(episode.get('kin_violated', []), dtype=bool).reshape(-1)

    has_coll = 'ego_collision' in episode
    has_off = 'ego_offroad' in episode
    if has_coll:
        coll = np.asarray(episode['ego_collision'], dtype=bool).reshape(-1)
        off = np.asarray(episode.get('ego_offroad', np.zeros_like(coll)), dtype=bool).reshape(-1)
    elif has_off:
        off = np.asarray(episode['ego_offroad'], dtype=bool).reshape(-1)
        coll = np.zeros_like(off, dtype=bool)
    else:
        coll = np.zeros(0, dtype=bool)
        off = np.zeros(0, dtype=bool)

    partner_viol = np.asarray(
        episode.get('partner_violation', episode.get('background_violation', np.zeros_like(coll))), dtype=bool
    ).reshape(-1)
    partner_ids = episode.get('partner_ids', None)
    clearances = np.asarray(episode.get('min_ego_clearance_m', []), dtype=np.float64).reshape(-1)
    step_ms = np.asarray(episode.get('oracle_step_ms', []), dtype=np.float64).reshape(-1)

    progress = float(episode.get('progress_m', 0.0))
    target = float(episode.get('target_progress_m', 1.0))
    risk_thresh = float(episode.get('risk_clearance_thresh_m', 1.5))

    min_clr = float(np.min(clearances)) if len(clearances) else float('inf')
    risk_hit = bool(min_clr < risk_thresh or coll.any())
    mean_ms = float(np.mean(step_ms)) if len(step_ms) else 0.0
    strict_rate = float(np.mean(strict_safe > 0)) if len(strict_safe) else 1.0
    relax_rate = float(np.mean(used_relax)) if len(used_relax) else 0.0
    fallback_rate = float(np.mean(used_fallback)) if len(used_fallback) else 0.0
    kin_viol_rate = float(np.mean(kin_viol)) if len(kin_viol) else 0.0

    partner_id_out = None
    if not coll.any() and not off.any():
        outcome = 'SOLVED' if progress >= target else 'FAIL_TIMEOUT'
        fail_step = None
    else:
        hit = np.flatnonzero(coll | off)
        k = int(hit[0])
        fail_step = k
        if len(partner_viol) > k and bool(partner_viol[k]) and bool(coll[k]):
            outcome = 'FAIL_BG_VIOLATION'
            if partner_ids is not None and len(partner_ids) > k:
                partner_id_out = partner_ids[k]
        elif len(strict_safe) > 0 and bool(np.any(strict_safe[max(0, k - 5):k + 1] == 0)):
            outcome = 'FAIL_ORACLE_UNSOLVABLE'
        else:
            outcome = 'FAIL_EGO_ERROR'

    return {
        'outcome': outcome,
        'solved': outcome == 'SOLVED',
        'fail_step': fail_step,
        'partner_id': partner_id_out,
        'progress_m': progress,
        'min_ego_clearance_m': min_clr,
        'risk_hit': risk_hit,
        'strict_feasible_rate': strict_rate,
        'relax_rate': relax_rate,
        'fallback_rate': fallback_rate,
        'oracle_kin_violation_rate': kin_viol_rate,
        'oracle_step_ms_mean': mean_ms,
    }
