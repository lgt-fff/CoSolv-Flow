"""Road-boundary & kinematically checked 7-primitive Frenet candidate corridor cluster E_valid.

Step 5.5 upgrades:
  - Smooth 0.6s quintic heading-alignment blend from actual ego (x0, y0, yaw0) onto each Frenet
    corridor so natural intersection/lane-change heading offsets (>8.6 deg) do not trigger false
    step-0 yaw-rate rejections (fixes 66.7% false corridor_infeasible under IDM).
  - Smooth low-speed evade acceleration starting strictly from true v0 (eliminates artificial
    max(v0, 2.0) velocity jump & false step-0 a_lon rejection for 0.3 < v0 < 1.65 m/s).
  - P0-2: Strictly separate valid_mask (all-False when infeasible) from fallback_idx/violation.
  - P1-6: Dynamic speed-adaptive SDF crop with automatic full-roadgraph fallback.
  - P1-7: Full kinematic feasibility check aligned with FrenetMPCOracle.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import LocalFrenetFrame, RoadGraphSDF, extract_sdc_state


def _quintic_blend(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5


def _wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _integrate_non_reversing(
    s0: float, v0: float, accel: float, horizon_steps: int, dt: float, v_max: float = 35.0
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate longitudinal arc-length s(t) and speed v(t) with strict v(t) >= 0."""
    s = np.empty(horizon_steps, dtype=np.float64)
    v = np.empty(horizon_steps, dtype=np.float64)
    v_cur = max(0.0, float(v0))
    s_cur = float(s0)
    for k in range(horizon_steps):
        v_next = float(np.clip(v_cur + accel * dt, 0.0, v_max))
        s_cur += 0.5 * (v_cur + v_next) * dt
        s[k] = s_cur
        v[k] = v_next
        v_cur = v_next
    return s, v


def _blend_from_ego_heading(
    traj_frenet: np.ndarray,
    s_seq: np.ndarray,
    s0: float,
    x0: float,
    y0: float,
    yaw0: float,
    align_dist_m: float = 12.0,
) -> np.ndarray:
    """Nonholonomic arc-length blend from ego's true heading ray onto the Frenet corridor.

    Blending by traveled arc-length `ds / align_dist_m` (rather than fixed time) enforces
    bounded curvature |kappa| at all speeds — a slow or braking car naturally stops along its
    actual heading with near-zero yaw-rate instead of crabbing sideways onto the centerline!
    """
    out = traj_frenet.copy()
    ds = np.maximum(0.0, s_seq - float(s0))
    hx = float(x0) + ds * np.cos(float(yaw0))
    hy = float(y0) + ds * np.sin(float(yaw0))
    q = _quintic_blend(ds / max(float(align_dist_m), 4.0))
    out[:, 0] = (1.0 - q) * hx + q * traj_frenet[:, 0]
    out[:, 1] = (1.0 - q) * hy + q * traj_frenet[:, 1]
    return out


def generate_corridors(
    state: Any,
    frame: LocalFrenetFrame,
    sdf: RoadGraphSDF | None = None,
    horizon_steps: int = 40,
    dt: float = 0.1,
    nominal: np.ndarray | None = None,
    a_min: float = -6.0,
    a_max: float = 3.0,
    a_lat_max: float = 4.5,
    jerk_max: float = 10.0,
    yaw_rate_max: float = 1.5,
) -> dict[str, Any]:
    """Generate 7 ego candidate corridor primitives with smooth heading alignment & full checks."""
    _, x0, y0, yaw0, vx0, vy0, length, width, z0 = extract_sdc_state(state)
    v0 = max(0.0, float(np.hypot(vx0, vy0)))
    H = int(horizon_steps)
    t = np.arange(1, H + 1, dtype=np.float64) * dt
    t_lat = min(3.0, t[-1])
    q_lat = _quintic_blend(t / max(t_lat, dt))

    sd0 = frame.xy_to_frenet(np.array([x0, y0], dtype=np.float64))
    s0, d0 = float(sd0[0]), float(sd0[1])

    # Distance needed to align initial heading mismatch with bounded steering curvature (<= 0.15 m^-1)
    ref_pt = frame.frenet_to_world(np.array([s0]), np.array([d0]))[0]
    dyaw0 = abs(float(_wrap_angle_np(np.array(ref_pt[2] - yaw0))))
    align_dist_m = max(10.0, 2.5 * dyaw0 / 0.12, v0 * 0.8)

    s_nom, v_nom = _integrate_non_reversing(s0, v0, 0.0, H, dt)
    if nominal is not None:
        nom = np.asarray(nominal, dtype=np.float64)
        if nom.ndim == 2 and nom.shape[0] >= H and nom.shape[1] >= 3:
            traj_nom = nom[:H, :3].copy()
        elif nom.ndim == 2 and nom.shape[0] > 0 and nom.shape[1] >= 3:
            pad = np.repeat(nom[-1:, :3], H - nom.shape[0], axis=0)
            traj_nom = np.concatenate((nom[:, :3], pad), axis=0)
        else:
            traj_nom = _blend_from_ego_heading(frame.frenet_to_world(s_nom, np.full(H, d0)), s_nom, s0, x0, y0, yaw0, align_dist_m)
    else:
        traj_nom = _blend_from_ego_heading(frame.frenet_to_world(s_nom, np.full(H, d0)), s_nom, s0, x0, y0, yaw0, align_dist_m)

    s_mild, v_mild = _integrate_non_reversing(s0, v0, -3.0, H, dt)
    s_hard, v_hard = _integrate_non_reversing(s0, v0, -5.5, H, dt)
    s_acc, v_acc = _integrate_non_reversing(s0, v0, 2.0, H, dt, v_max=max(v0 + 8.0, 20.0))

    can_lateral = v0 > 0.3
    d_const = np.full(H, d0, dtype=np.float64)

    if can_lateral:
        # Step 5.5 fix: start strictly from true v0 with legal acceleration & arc-length-bounded lateral shift
        ev_accel = 1.5 if v0 < 2.0 else 0.0
        s_ev, v_ev = _integrate_non_reversing(s0, v0, ev_accel, H, dt, v_max=max(v0, 3.0))
        s_be, v_be = _integrate_non_reversing(s0, v0, -3.5, H, dt)
        q_ev = np.minimum(q_lat, _quintic_blend(np.maximum(0.0, s_ev - s0) / 14.0))
        q_be = np.minimum(q_lat, _quintic_blend(np.maximum(0.0, s_be - s0) / 14.0))
        d_left = d0 + 3.2 * q_ev
        d_right = d0 - 3.2 * q_ev
        d_be_l = d0 + 2.8 * q_be
        d_be_r = d0 - 2.8 * q_be
    else:
        # Low-speed safeguard: zero lateral teleportation when stationary!
        s_ev, v_ev = s_nom, v_nom
        s_be, v_be = s_hard, v_hard
        d_left = d_const
        d_right = d_const
        d_be_l = d_const
        d_be_r = d_const

    traj_mild = _blend_from_ego_heading(frame.frenet_to_world(s_mild, d_const), s_mild, s0, x0, y0, yaw0, align_dist_m)
    traj_hard = _blend_from_ego_heading(frame.frenet_to_world(s_hard, d_const), s_hard, s0, x0, y0, yaw0, align_dist_m)
    traj_acc = _blend_from_ego_heading(frame.frenet_to_world(s_acc, d_const), s_acc, s0, x0, y0, yaw0, align_dist_m)
    traj_left = _blend_from_ego_heading(frame.frenet_to_world(s_ev, d_left), s_ev, s0, x0, y0, yaw0, align_dist_m)
    traj_right = _blend_from_ego_heading(frame.frenet_to_world(s_ev, d_right), s_ev, s0, x0, y0, yaw0, align_dist_m)

    traj_be_l = _blend_from_ego_heading(frame.frenet_to_world(s_be, d_be_l), s_be, s0, x0, y0, yaw0, align_dist_m)
    traj_be_r = _blend_from_ego_heading(frame.frenet_to_world(s_be, d_be_r), s_be, s0, x0, y0, yaw0, align_dist_m)

    # P1-6: Dynamic SDF crop radius covering full horizon reach + safety margin
    crop_radius = RoadGraphSDF.recommended_crop_radius(
        v0, horizon_s=H * dt, length=length, margin_m=20.0, min_radius=65.0
    )
    local_sdf = (
        sdf.crop_local(np.array([x0, y0], dtype=np.float32), radius=crop_radius)
        if (sdf is not None and sdf.num_edges > 0)
        else sdf
    )
    sdf_out_of_crop = False
    if can_lateral and local_sdf is not None and local_sdf.num_edges > 0:
        pair = np.stack((traj_be_l, traj_be_r), axis=0)
        pair_sd_t, ooc_pair = local_sdf.signed_distance_bboxes_checked(
            pair[:, :, :2], pair[:, :, 2], length, width, z=z0
        )
        sdf_out_of_crop = sdf_out_of_crop or ooc_pair
        pair_sd = pair_sd_t.detach().cpu().numpy().max(axis=-1)
        traj_be = traj_be_l if pair_sd[0] <= pair_sd[1] else traj_be_r
    else:
        traj_be = traj_be_l

    names = ['nominal', 'mild_brake', 'hard_brake', 'accel', 'left_evade', 'right_evade', 'brake_evade']
    trajs = np.stack((traj_nom, traj_mild, traj_hard, traj_acc, traj_left, traj_right, traj_be), axis=0).astype(np.float32)
    speeds = np.stack((v_nom, v_mild, v_hard, v_acc, v_ev, v_ev, v_be), axis=0)

    # P1-7: Full kinematic feasibility check aligned with FrenetMPCOracle
    kin_valid = np.ones(7, dtype=bool)
    kin_fail_reasons: list[list[str]] = [[] for _ in range(7)]
    if not can_lateral:
        for i in range(4, 7):
            kin_valid[i] = False
            kin_fail_reasons[i].append('low_speed_lateral_disabled')

    for i in range(7):
        dxy = np.diff(trajs[i, :, :2], axis=0, prepend=np.array([[x0, y0]], dtype=np.float32))
        step_d = np.hypot(dxy[:, 0], dxy[:, 1])
        moving = step_d > 0.05
        # Keep true yaw0 when nearly stationary; use path tangent when moving
        trajs[i, :, 2] = yaw0
        if moving.any():
            trajs[i, moving, 2] = np.arctan2(dxy[moving, 1], dxy[moving, 0])
            # Propagate last valid heading forward once stopped so braking corridors don't jump heading
            last_h = float(yaw0)
            for k_step in range(H):
                if moving[k_step]:
                    last_h = float(trajs[i, k_step, 2])
                else:
                    trajs[i, k_step, 2] = last_h

        v_seq = step_d.astype(np.float64) / dt if (i == 0 and nominal is not None) else speeds[i]
        v_prev = np.r_[v0, v_seq[:-1]]
        a_lon = (v_seq - v_prev) / dt
        jerk = np.abs(np.diff(a_lon)) / dt if len(a_lon) > 1 else np.zeros(1)
        yaw_prev = np.r_[yaw0, trajs[i, :-1, 2]]
        yr = _wrap_angle_np(trajs[i, :, 2] - yaw_prev) / dt
        v_mid = 0.5 * (v_prev + v_seq)
        max_alat = float(np.max(np.abs(v_mid * yr)))
        max_yr = float(np.max(np.abs(yr)))
        min_alon = float(np.min(a_lon))
        max_alon = float(np.max(a_lon))
        max_jerk = float(np.max(jerk))
        min_v = float(np.min(v_seq))

        if min_v < -1e-6:
            kin_valid[i] = False
            kin_fail_reasons[i].append(f'neg_speed({min_v:.2f})')
        if min_alon < a_min - 0.5 or max_alon > a_max + 0.5:
            kin_valid[i] = False
            kin_fail_reasons[i].append(f'a_lon({min_alon:.2f},{max_alon:.2f})')
        if max_alat > a_lat_max + 0.5:
            kin_valid[i] = False
            kin_fail_reasons[i].append(f'a_lat({max_alat:.2f})')
        if max_jerk > jerk_max + 2.0:
            moving_jerk = jerk[v_seq[1:] > 0.2] if len(jerk) > 0 else np.zeros(0)
            if len(moving_jerk) > 0 and float(np.max(moving_jerk)) > jerk_max + 2.0:
                kin_valid[i] = False
                kin_fail_reasons[i].append(f'jerk({float(np.max(moving_jerk)):.2f})')
        if max_yr > yaw_rate_max:
            kin_valid[i] = False
            kin_fail_reasons[i].append(f'yaw_rate({max_yr:.2f})')

    if local_sdf is not None and local_sdf.num_edges > 0:
        init_sd_t, ooc_init = local_sdf.signed_distance_bboxes_checked(
            np.array([x0, y0], dtype=np.float32), np.array(yaw0, dtype=np.float32), length, width, z=z0
        )
        init_sd = float(init_sd_t.detach().cpu().item())
        thresh = max(0.0, init_sd + 0.05) if init_sd > 0.0 else 0.0
        sd_all_t, ooc_all = local_sdf.signed_distance_bboxes_checked(
            trajs[:, :, :2], trajs[:, :, 2], length, width, z=z0
        )
        sdf_out_of_crop = sdf_out_of_crop or ooc_init or ooc_all
        sd_all = sd_all_t.detach().cpu().numpy()
        max_sd = sd_all.max(axis=-1)
        road_valid = max_sd <= thresh
    else:
        max_sd = np.zeros(7, dtype=np.float32)
        road_valid = np.ones(7, dtype=bool)

    # P0-2: Strictly separate valid_mask from fallback! Never set valid_mask[fallback_idx] = True when infeasible!
    valid_mask = kin_valid & road_valid
    has_valid_corridor = bool(valid_mask.any())
    corridor_infeasible = not has_valid_corridor
    fallback_idx = None
    fallback_violation = 0.0
    if corridor_infeasible:
        kin_candidates = np.flatnonzero(kin_valid)
        fallback_idx = (
            int(kin_candidates[int(np.argmin(max_sd[kin_candidates]))])
            if len(kin_candidates)
            else int(np.argmin(max_sd))
        )
        fallback_violation = float(max(0.0, float(max_sd[fallback_idx])))

    return {
        'names': names,
        'trajs': trajs,
        'valid_mask': valid_mask,
        'kin_valid': kin_valid,
        'road_valid': road_valid,
        'kin_fail_reasons': kin_fail_reasons,
        'has_valid_corridor': has_valid_corridor,
        'corridor_infeasible': corridor_infeasible,
        'fallback_idx': fallback_idx,
        'fallback_violation': float(fallback_violation),
        'sdf_out_of_crop': bool(sdf_out_of_crop),
        'sdf_crop_radius': float(crop_radius),
        'max_signed_dist': max_sd.astype(np.float32),
        'nominal_idx': 0,
        'ego_size': (float(length), float(width)),
        'ego_z': float(z0),
    }
