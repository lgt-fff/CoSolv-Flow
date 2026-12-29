#!/usr/bin/env python3
"""Official CAT (CoRL 2023, Zhang et al.) External Baseline Evaluator in Waymax Closed-Loop.

Uses the exact official metadriverse/cat DenseTNT traffic prior (densetnt.bin) and factorized
safety-critical importance resampling (P1 * P2 * P3 collision scoring with min-distance fallback)
evaluated under the exact same WOMD v1.2 300-scene split, Waymax primary safety metrics,
FrenetMPCOracle, and Waymax native IDMRoutePolicy used in `eval_step5_formal.py`.
"""
from __future__ import annotations

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import hashlib
import json
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any

# Python 3.10+ stdlib pickle supports protocol 5 natively (needed by official advgen/structs.py)
sys.modules.setdefault('pickle5', pickle)

ROOT = Path(__file__).resolve().parents[1]
CAT_ROOT = ROOT / 'external_baselines' / 'cat'
sys.path[:0] = [str(CAT_ROOT), str(ROOT), str(ROOT / 'VBD'), str(ROOT / 'scripts')]

# Always import torch before tensorflow/jax on Linux cu128 + tf-cpu
import torch
import matplotlib
matplotlib.use('Agg')
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import jax
jax.config.update('jax_platform_name', 'cpu')

from waymax import agents, dynamics
from waymax.config import DataFormat, DatasetConfig, EnvironmentConfig, ObjectType

from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.sim_actor import sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment

from cosolv.geometry import LocalFrenetFrame, RoadGraphSDF, extract_sdc_state
from cosolv.mpc_oracle import FrenetMPCOracle, classify_oracle_episode
from eval_waymax_baselines import compute_step_metrics, current_valid, restore_background
from eval_step4_local_smoke import (
    calculate_group_metrics,
    check_partner_violation,
    compute_ego_min_clearance,
)
from eval_step5_formal import (
    calculate_window_bg_metrics,
    compute_kinematics_histograms,
    extract_log_replay_reference,
    load_completed_keys,
    resolve_shard_path,
)

# Official CAT (metadriverse/cat) modules
import advgen.utils
from advgen.modeling.vectornet import VectorNet
from advgen.adv_utils import process_data
from advgen.adv_generator import Intersect, get_polyline_yaw, moving_average


def wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def load_cat_model(ckpt_path: Path, device: str = 'cuda'):
    p = argparse.ArgumentParser()
    advgen.utils.add_argument(p)
    p.set_defaults(
        other_params=[
            'l1_loss', 'densetnt', 'goals_2D', 'enhance_global_graph',
            'laneGCN', 'point_sub_graph', 'laneGCN-4', 'stride_10_2',
            'raster', 'train_pair_interest',
        ],
        mode_num=32,
    )
    args = p.parse_args([])
    logger = logging.getLogger('cat_external')
    logger.setLevel(logging.WARNING)
    advgen.utils.init(args, logger)
    model = VectorNet(args).to(device).eval()
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
    return model, args


def waymax_scenario_to_cat_features(scenario, ego_idx: int, adv_idx: int, scenario_id: str = 'template'):
    """Convert Waymax SimulatorState (WOMD v1.2) directly to official CAT/DenseTNT input dict."""
    rg = scenario.roadgraph_points
    rg_valid = np.asarray(rg.valid, dtype=bool).reshape(-1)
    rg_types = np.asarray(rg.types, dtype=np.int64).reshape(-1)
    rg_ids_all = np.asarray(rg.ids, dtype=np.int64).reshape(-1)
    rg_x_all = np.asarray(rg.x, dtype=np.float32).reshape(-1)
    rg_y_all = np.asarray(rg.y, dtype=np.float32).reshape(-1)
    # WOMD v1.2 adds type=20 (DRIVEWAY); official CAT DenseTNT raster asserts 0 <= type < 20,
    # 0 <= lane_id < 1000, and points_per_lane < 2500. Remap valid lane IDs contiguously to [0, 999).
    rg_ok = rg_valid & (rg_types >= 0) & (rg_types < 20)
    v_idx = np.flatnonzero(rg_ok)
    ex0 = float(np.asarray(scenario.log_trajectory.x)[ego_idx, 10])
    ey0 = float(np.asarray(scenario.log_trajectory.y)[ego_idx, 10])
    if len(v_idx) > 20000:
        d2 = (rg_x_all[v_idx] - ex0) ** 2 + (rg_y_all[v_idx] - ey0) ** 2
        keep = np.argpartition(d2, 20000)[:20000]
        v_idx = np.sort(v_idx[keep])

    # Group by original lane id, keep closest <= 990 lanes and <= 2400 points per lane
    lane_groups: dict[int, list[int]] = {}
    for idx_pt in v_idx.tolist():
        lid = int(rg_ids_all[idx_pt])
        lane_groups.setdefault(lid, []).append(idx_pt)
    if len(lane_groups) > 990:
        lane_order = sorted(
            lane_groups.keys(),
            key=lambda lid: float(np.min((rg_x_all[lane_groups[lid]] - ex0) ** 2 + (rg_y_all[lane_groups[lid]] - ey0) ** 2)),
        )[:990]
    else:
        lane_order = list(lane_groups.keys())
    id_remap = {lid: new_id for new_id, lid in enumerate(lane_order)}
    kept_idx_list: list[int] = []
    kept_new_ids: list[int] = []
    for lid in lane_order:
        pts = lane_groups[lid][:2400]
        kept_idx_list.extend(pts)
        kept_new_ids.extend([id_remap[lid]] * len(pts))
    if len(kept_idx_list) > 20000:
        kept_idx_list = kept_idx_list[:20000]
        kept_new_ids = kept_new_ids[:20000]
    v_idx = np.asarray(kept_idx_list, dtype=np.int64)
    v_new_ids = np.asarray(kept_new_ids, dtype=np.int64)

    map_features = {
        'roadgraph_samples/dir': np.full([20000, 3], -1.0, dtype=np.float32),
        'roadgraph_samples/id': np.full([20000, 1], -1, dtype=np.int64),
        'roadgraph_samples/type': np.full([20000, 1], -1, dtype=np.int64),
        'roadgraph_samples/valid': np.full([20000, 1], 0, dtype=np.int64),
        'roadgraph_samples/xyz': np.full([20000, 3], -1.0, dtype=np.float32),
    }
    n_rg = len(v_idx)
    if n_rg > 0:
        map_features['roadgraph_samples/xyz'][:n_rg, 0] = rg_x_all[v_idx]
        map_features['roadgraph_samples/xyz'][:n_rg, 1] = rg_y_all[v_idx]
        map_features['roadgraph_samples/xyz'][:n_rg, 2] = np.asarray(rg.z)[v_idx]
        map_features['roadgraph_samples/dir'][:n_rg, 0] = np.asarray(rg.dir_x)[v_idx]
        map_features['roadgraph_samples/dir'][:n_rg, 1] = np.asarray(rg.dir_y)[v_idx]
        map_features['roadgraph_samples/dir'][:n_rg, 2] = np.asarray(rg.dir_z)[v_idx]
        map_features['roadgraph_samples/id'][:n_rg, 0] = v_new_ids
        map_features['roadgraph_samples/type'][:n_rg, 0] = rg_types[v_idx]
        map_features['roadgraph_samples/valid'][:n_rg, 0] = 1

    log = scenario.log_trajectory
    meta = scenario.object_metadata
    n_obj = int(log.x.shape[0])
    order = [int(ego_idx), int(adv_idx)] + [i for i in range(n_obj) if i not in (int(ego_idx), int(adv_idx))]
    order = order[:128]
    m = len(order)

    state_features = {
        'state/id': np.full([128], -1, dtype=np.int64),
        'state/type': np.full([128], 0, dtype=np.int64),
        'state/is_sdc': np.full([128], 0, dtype=np.int64),
        'state/tracks_to_predict': np.full([128], 0, dtype=np.int64),
        'state/objects_of_interest': np.full([128], 0, dtype=np.int64),
    }
    state_features['state/id'][:m] = np.asarray(meta.ids, dtype=np.int64)[order]
    state_features['state/type'][:m] = np.asarray(meta.object_types, dtype=np.int64)[order]
    state_features['state/is_sdc'][0] = 1
    state_features['state/tracks_to_predict'][:2] = 1
    state_features['state/objects_of_interest'][:2] = 1

    x = np.asarray(log.x, dtype=np.float32)[order]
    y = np.asarray(log.y, dtype=np.float32)[order]
    z = np.asarray(log.z, dtype=np.float32)[order]
    yaw = np.asarray(log.yaw, dtype=np.float32)[order]
    vx = np.asarray(log.vel_x, dtype=np.float32)[order]
    vy = np.asarray(log.vel_y, dtype=np.float32)[order]
    vel_yaw = np.arctan2(vy, vx).astype(np.float32)
    length = np.asarray(log.length, dtype=np.float32)[order]
    width = np.asarray(log.width, dtype=np.float32)[order]
    height = np.asarray(log.height, dtype=np.float32)[order]
    valid = np.asarray(log.valid, dtype=np.int64)[order]

    fields = {
        'x': (x, np.float32, -1.0),
        'y': (y, np.float32, -1.0),
        'z': (z, np.float32, -1.0),
        'bbox_yaw': (yaw, np.float32, -1.0),
        'vel_yaw': (vel_yaw, np.float32, -1.0),
        'velocity_x': (vx, np.float32, -1.0),
        'velocity_y': (vy, np.float32, -1.0),
        'length': (length, np.float32, -1.0),
        'width': (width, np.float32, -1.0),
        'height': (height, np.float32, -1.0),
        'valid': (valid, np.int64, 0),
    }
    for split, s0, s1 in [('past', 0, 10), ('current', 10, 11), ('future', 11, 91)]:
        T = s1 - s0
        for fname, (arr, dtype, fill) in fields.items():
            buf = np.full([128, T], fill, dtype=dtype)
            buf[:m, :] = arr[:, s0:s1]
            state_features[f'state/{split}/{fname}'] = buf

    tl = scenario.log_traffic_light
    n_tl = min(16, int(tl.x.shape[0]))
    tl_features = {}
    for split, s0, s1 in [('past', 0, 10), ('current', 10, 11)]:
        T = s1 - s0
        for fname, dtype, fill, src in [
            ('state', np.int64, -1, np.asarray(tl.state, dtype=np.int64)),
            ('valid', np.int64, 0, np.asarray(tl.valid, dtype=np.int64)),
            ('id', np.int64, -1, np.asarray(tl.lane_ids, dtype=np.int64)),
            ('x', np.float32, -1.0, np.asarray(tl.x, dtype=np.float32)),
            ('y', np.float32, -1.0, np.asarray(tl.y, dtype=np.float32)),
            ('z', np.float32, -1.0, np.asarray(tl.z, dtype=np.float32)),
        ]:
            buf = np.full([T, 16], fill, dtype=dtype)
            if n_tl > 0:
                buf[:, :n_tl] = src[:n_tl, s0:s1].T
            tl_features[f'traffic_light_state/{split}/{fname}'] = buf

    feats = {}
    feats.update(map_features)
    feats.update(state_features)
    feats.update(tl_features)
    feats['scenario/id'] = np.array([scenario_id])
    return {k: tf.convert_to_tensor(v) for k, v in feats.items()}


def cat_resample_adversary(
    trajs_OV: np.ndarray,
    probs_OV_raw: np.ndarray,
    traj_AV: np.ndarray,
    ego_len: float,
    ego_wid: float,
    adv_len: float,
    adv_wid: float,
) -> tuple[int, bool]:
    """Exact official CAT factorized safety-critical resampling from advgen/adv_generator.py."""
    probs_OV = np.array(probs_OV_raw, dtype=np.float64).copy()
    if len(probs_OV) > 6:
        probs_OV[6:] = probs_OV[6]
    probs_OV = np.exp(probs_OV - np.max(probs_OV))
    probs_OV = probs_OV / np.sum(probs_OV)

    n_modes = len(probs_OV)
    res = np.zeros(n_modes, dtype=np.float64)
    min_dist = np.full(n_modes, fill_value=1e6, dtype=np.float64)

    traj_AV_sub = traj_AV[::5]
    yaw_AV = get_polyline_yaw(traj_AV)[::5].reshape(-1, 1)
    cos_a, sin_a = np.cos(yaw_AV), np.sin(yaw_AV)
    bbox_AV = np.concatenate((
        traj_AV_sub, yaw_AV,
        traj_AV_sub[:, 0:1] + 0.5 * ego_len * cos_a + 0.5 * ego_wid * sin_a,
        traj_AV_sub[:, 1:2] + 0.5 * ego_len * sin_a - 0.5 * ego_wid * cos_a,
        traj_AV_sub[:, 0:1] + 0.5 * ego_len * cos_a - 0.5 * ego_wid * sin_a,
        traj_AV_sub[:, 1:2] + 0.5 * ego_len * sin_a + 0.5 * ego_wid * cos_a,
        traj_AV_sub[:, 0:1] - 0.5 * ego_len * cos_a - 0.5 * ego_wid * sin_a,
        traj_AV_sub[:, 1:2] - 0.5 * ego_len * sin_a + 0.5 * ego_wid * cos_a,
        traj_AV_sub[:, 0:1] - 0.5 * ego_len * cos_a + 0.5 * ego_wid * sin_a,
        traj_AV_sub[:, 1:2] - 0.5 * ego_len * sin_a - 0.5 * ego_wid * cos_a,
    ), axis=1)

    rad_sum = np.hypot(0.5 * ego_len, 0.5 * ego_wid) + np.hypot(0.5 * adv_len, 0.5 * adv_wid)

    for j, prob_OV in enumerate(probs_OV):
        traj_OV_sub = trajs_OV[j][::5]
        yaw_OV = get_polyline_yaw(trajs_OV[j])[::5].reshape(-1, 1)
        cos_o, sin_o = np.cos(yaw_OV), np.sin(yaw_OV)
        bbox_OV = np.concatenate((
            traj_OV_sub, yaw_OV,
            traj_OV_sub[:, 0:1] + 0.5 * adv_len * cos_o + 0.5 * adv_wid * sin_o,
            traj_OV_sub[:, 1:2] + 0.5 * adv_len * sin_o - 0.5 * adv_wid * cos_o,
            traj_OV_sub[:, 0:1] + 0.5 * adv_len * cos_o - 0.5 * adv_wid * sin_o,
            traj_OV_sub[:, 1:2] + 0.5 * adv_len * sin_o + 0.5 * adv_wid * cos_o,
            traj_OV_sub[:, 0:1] - 0.5 * adv_len * cos_o - 0.5 * adv_wid * sin_o,
            traj_OV_sub[:, 1:2] - 0.5 * adv_len * sin_o + 0.5 * adv_wid * cos_o,
            traj_OV_sub[:, 0:1] - 0.5 * adv_len * cos_o + 0.5 * adv_wid * sin_o,
            traj_OV_sub[:, 1:2] - 0.5 * adv_len * sin_o - 0.5 * adv_wid * cos_o,
        ), axis=1)

        P3 = 0.0
        uncertainty = 1.0
        alpha = 0.99
        for row_a, row_o in zip(bbox_AV, bbox_OV):
            uncertainty *= alpha
            Cx1, Cy1, _, xA, yA, xB, yB, xC, yC, xD, yD = row_a
            Cx2, Cy2, _, xE, yE, xF, yF, xG, yG, xH, yH = row_o
            d = np.hypot(Cx1 - Cx2, Cy1 - Cy2)
            if d < min_dist[j]:
                min_dist[j] = d
            if d < rad_sum:
                edges_a = ([xA, yA, xB, yB], [xB, yB, xC, yC], [xC, yC, xD, yD], [xD, yD, xA, yA])
                edges_o = ([xE, yE, xF, yF], [xF, yF, xG, yG], [xG, yG, xH, yH], [xH, yH, xE, yE])
                hit = False
                for ea in edges_a:
                    for eo in edges_o:
                        if Intersect(ea, eo):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    P3 = uncertainty
                    break
        res[j] = prob_OV * P3

    if np.any(res > 0):
        return int(np.argmax(res)), True
    return int(np.argmin(min_dist)), False


def traj_xy_to_waymax_states(
    adv_past_xy: np.ndarray,
    adv_future_xy: np.ndarray,
    init_yaw: float,
    dt: float = 0.1,
) -> np.ndarray:
    """Convert CAT 80-step (x, y) future into Waymax StateDynamics [80, 5] = [x, y, yaw, vx, vy]."""
    pos = np.concatenate([adv_past_xy, adv_future_xy], axis=0).astype(np.float64)  # [91, 2]
    diff = np.diff(pos, axis=0)  # [90, 2], diff[k] = pos[k+1] - pos[k]
    vel = diff / dt  # vel[10..89] corresponds to future steps 0..79 (t=11..90)

    # Compute smooth heading, keeping previous yaw at near-stationary displacements (<0.15 m/step)
    # so sub-decimeter DenseTNT jitter does not induce artificial yaw spikes in low-speed traffic
    raw_yaw = np.empty(len(pos), dtype=np.float64)
    raw_yaw[0] = init_yaw
    for k in range(1, len(pos)):
        dx, dy = pos[k, 0] - pos[k - 1, 0], pos[k, 1] - pos[k - 1, 1]
        if np.hypot(dx, dy) > 0.15:
            raw_yaw[k] = np.arctan2(dy, dx)
        else:
            raw_yaw[k] = raw_yaw[k - 1]
    raw_yaw[10] = init_yaw
    # Unwrap and smooth future yaw gently like CAT's moving_average(window=5)
    unwrapped = np.unwrap(raw_yaw)
    smooth_yaw = wrap_angle_np(moving_average(unwrapped, window_size=5))

    fut_xy = adv_future_xy.astype(np.float64)
    fut_yaw = smooth_yaw[11:91]
    fut_vx = vel[10:90, 0]
    fut_vy = vel[10:90, 1]
    return np.stack([fut_xy[:, 0], fut_xy[:, 1], fut_yaw, fut_vx, fut_vy], axis=-1).astype(np.float32)


def select_cat_opponent(scenario, ego_idx: int, av_future_xy: np.ndarray) -> tuple[int, bool]:
    """Select the opponent vehicle faithfully to CAT: OOI non-ego vehicle if valid, else closest interactive vehicle."""
    meta = scenario.object_metadata
    log = scenario.log_trajectory
    cur_valid = np.asarray(log.valid)[:, 10] > 0
    obj_types = np.asarray(meta.object_types)
    ooi = np.asarray(meta.objects_of_interest) > 0
    cands = [i for i in range(len(cur_valid)) if i != ego_idx and cur_valid[i] and obj_types[i] == 1]
    if not cands:
        # Fallback to any valid non-ego agent
        cands = [i for i in range(len(cur_valid)) if i != ego_idx and cur_valid[i]]
    ooi_cands = [i for i in cands if ooi[i]]
    lx = np.asarray(log.x, dtype=np.float64)
    ly = np.asarray(log.y, dtype=np.float64)
    lv = np.asarray(log.valid, dtype=bool)

    def min_dist_to_av(idx: int) -> float:
        vm = lv[idx, 11:91]
        if vm.any():
            d = np.hypot(lx[idx, 11:91][vm] - av_future_xy[vm, 0], ly[idx, 11:91][vm] - av_future_xy[vm, 1])
            return float(d.min())
        return float(np.hypot(lx[idx, 10] - lx[ego_idx, 10], ly[idx, 10] - ly[ego_idx, 10]))

    if ooi_cands:
        best = min(ooi_cands, key=min_dist_to_av)
        return int(best), True
    best = min(cands, key=min_dist_to_av)
    return int(best), False


def rollout_round1_av(env, scenario, ego_planner: str, frame: LocalFrenetFrame, sdf_cpu: RoadGraphSDF, ego_idm_fn, oracle_candidates: int):
    """Official CAT Round 1: log target ego planner trajectory in the raw (Log-Replay) scenario."""
    state = env.reset(scenario)
    ego_idx = int(np.argmax(np.asarray(state.object_metadata.is_sdc)))
    n_steps = int(state.remaining_timesteps)
    oracle = FrenetMPCOracle(frame=frame, sdf=sdf_cpu, num_candidates=oracle_candidates) if ego_planner == 'oracle' else None
    av_xy = np.zeros((n_steps, 2), dtype=np.float64)
    for t in range(n_steps):
        if ego_planner == 'oracle':
            ego_out = oracle.plan(state)
        else:
            ego_out = ego_idm_fn({}, state, None, None)
        ns = env.step_sim_agent(state, [ego_out])
        state = restore_background(ns, ego_out.is_controlled)
        tr = state.current_sim_trajectory
        av_xy[t, 0] = float(np.asarray(tr.x).reshape(-1)[ego_idx])
        av_xy[t, 1] = float(np.asarray(tr.y).reshape(-1)[ego_idx])
    return av_xy


def run_cat_episode(
    env,
    scenario,
    scenario_id: str,
    shard: str,
    sdf_cpu: RoadGraphSDF,
    frame: LocalFrenetFrame,
    ego_planner: str,
    cat_model,
    cat_args,
    ego_idm_fn,
    seed: int,
    oracle_candidates: int = 120,
    config_hash: str = '',
) -> dict[str, Any]:
    set_seed(seed)
    state0 = env.reset(scenario)
    start_t = int(state0.timestep)
    ego_idx, x_start, y_start, *_ = extract_sdc_state(state0)
    s_start = float(frame.xy_to_frenet(np.array([x_start, y_start]))[0])
    n_steps = int(state0.remaining_timesteps)
    n_obj = len(current_valid(state0))

    log_ego_progress_m, log_sp, log_val = extract_log_replay_reference(scenario, frame, ego_idx, start_t, n_steps)
    target_prog = 0.0 if log_ego_progress_m < 1.0 else min(5.0, 0.3 * log_ego_progress_m)

    # Round 1: log ego trajectory under raw scenario (official CAT protocol)
    av_future_xy = rollout_round1_av(env, scenario, ego_planner, frame, sdf_cpu, ego_idm_fn, oracle_candidates)
    adv_idx, adv_is_ooi = select_cat_opponent(scenario, ego_idx, av_future_xy)

    # CAT adversarial generation (DenseTNT prior + official factorized resampling)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_gen0 = time.perf_counter()
    feats = waymax_scenario_to_cat_features(scenario, ego_idx, adv_idx, scenario_id)
    batch_data = process_data(feats, cat_args)
    cat_used_fallback_log = False
    cat_coll_mode_found = False
    if len(batch_data) > 0 and len(batch_data[0]) >= 2:
        with torch.no_grad():
            pred_traj, pred_score, _ = cat_model(batch_data[0], 'cuda')
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        trajs_OV = np.asarray(pred_traj[1], dtype=np.float64)
        probs_OV = np.asarray(pred_score[1], dtype=np.float64)
        ego_len = float(np.asarray(scenario.log_trajectory.length)[ego_idx, 10])
        ego_wid = float(np.asarray(scenario.log_trajectory.width)[ego_idx, 10])
        adv_len = float(np.asarray(scenario.log_trajectory.length)[adv_idx, 10])
        adv_wid = float(np.asarray(scenario.log_trajectory.width)[adv_idx, 10])
        best_j, cat_coll_mode_found = cat_resample_adversary(
            trajs_OV, probs_OV, av_future_xy, ego_len, ego_wid, adv_len, adv_wid
        )
        adv_future_xy = trajs_OV[best_j]
        adv_past_xy = np.stack([
            np.asarray(scenario.log_trajectory.x)[adv_idx, :11],
            np.asarray(scenario.log_trajectory.y)[adv_idx, :11],
        ], axis=-1)
        init_yaw = float(np.asarray(scenario.log_trajectory.yaw)[adv_idx, 10])
        adv_states = traj_xy_to_waymax_states(adv_past_xy, adv_future_xy, init_yaw, dt=0.1)
    else:
        cat_used_fallback_log = True
        adv_states = None
    cat_gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    # Round 2: Closed-loop rollout with CAT adversary + Log-Replay background + target ego planner
    state = env.reset(scenario)
    oracle = FrenetMPCOracle(frame=frame, sdf=sdf_cpu, num_candidates=oracle_candidates) if ego_planner == 'oracle' else None
    frames = [compute_step_metrics(state)]
    masks = [current_valid(state)]
    ctrl_step_mask = np.zeros((n_steps + 1, n_obj), dtype=bool)
    leader_step_mask = np.zeros((n_steps + 1, n_obj), dtype=bool)
    speed_rec = np.zeros((n_steps, n_obj), dtype=np.float64)

    init_ego_coll = bool(np.asarray(frames[0]['overlap'].value)[ego_idx] > 0)
    init_ego_off = bool(np.asarray(frames[0]['offroad'].value)[ego_idx] > 0)

    ego_coll, ego_off = [], []
    strict_safe, used_relax, used_fallback, kin_viol, oracle_ooc = [], [], [], [], []
    partner_viol, partner_ids, clearances, ego_plan_ms = [], [], [], []

    t_loop0 = time.perf_counter()
    for t in range(n_steps):
        t_ep0 = time.perf_counter()
        if ego_planner == 'oracle':
            ego_out = oracle.plan(state)
            od = oracle.last_diagnostics
            strict_safe.append(od['strict_safe_count'])
            used_relax.append(od['used_relax'])
            used_fallback.append(od['used_fallback'])
            kin_viol.append(od['kin_violated'])
            oracle_ooc.append(bool(od.get('sdf_out_of_crop', False)))
            ego_plan_ms.append(float(od['oracle_step_ms']))
        else:
            ego_out = ego_idm_fn({}, state, None, None)
            ego_plan_ms.append((time.perf_counter() - t_ep0) * 1000.0)

        curr_v = current_valid(state)
        if adv_states is not None and curr_v[adv_idx]:
            adv_act = sample_to_action(
                adv_states[t:t + 1], np.ones(1, dtype=bool), [adv_idx], len(curr_v)
            )
            ctrl_step_mask[t + 1, adv_idx] = True
            leader_step_mask[t + 1, adv_idx] = True
            controlled = adv_act.is_controlled | ego_out.is_controlled
            ns = env.step_sim_agent(state, [adv_act, ego_out])
        else:
            controlled = ego_out.is_controlled
            ns = env.step_sim_agent(state, [ego_out])
        state = restore_background(ns, controlled)

        tr_now = state.current_sim_trajectory
        speed_rec[t] = np.hypot(
            np.asarray(tr_now.vel_x, dtype=np.float64).reshape(-1),
            np.asarray(tr_now.vel_y, dtype=np.float64).reshape(-1),
        )

        m = compute_step_metrics(state)
        frames.append(m)
        masks.append(current_valid(state))

        coll_now = bool(np.asarray(m['overlap'].value)[ego_idx] > 0) and not init_ego_coll
        off_now = bool(np.asarray(m['offroad'].value)[ego_idx] > 0) and not init_ego_off
        if not coll_now:
            init_ego_coll = False
        if not off_now:
            init_ego_off = False
        ego_coll.append(coll_now)
        ego_off.append(off_now)

        if coll_now:
            pv, pid = check_partner_violation(state, ego_idx, frames, masks, len(frames) - 1)
        else:
            pv, pid = False, None
        partner_viol.append(pv)
        partner_ids.append(pid)
        clearances.append(compute_ego_min_clearance(state))

    total_e2e_ms = (time.perf_counter() - t_loop0) * 1000.0 + cat_gen_ms

    all_bg_mask = np.ones(n_obj, dtype=bool)
    all_bg_mask[ego_idx] = False
    ego_only_mask = ~all_bg_mask
    ctrl_bg_ever_mask = ctrl_step_mask[1:].any(axis=0) & all_bg_mask

    wm_ego = calculate_group_metrics(frames, masks, ego_only_mask)
    wm_all_bg = calculate_group_metrics(frames, masks, all_bg_mask)
    wm_ctrl_bg_obj = calculate_group_metrics(frames, masks, ctrl_bg_ever_mask)
    wm_ctrl_bg_win = calculate_window_bg_metrics(frames, masks, ctrl_step_mask, ego_idx)
    wm_leader_raw = calculate_window_bg_metrics(frames, masks, leader_step_mask, ego_idx)
    wm_leader_win = {
        'leader_win_collision': wm_leader_raw['ctrl_bg_win_collision'],
        'leader_win_offroad': wm_leader_raw['ctrl_bg_win_offroad'],
        'leader_win_kin_infeas': wm_leader_raw['ctrl_bg_win_kin_infeas'],
        'leader_exposure_steps_mean': wm_leader_raw['ctrl_bg_exposure_steps_mean'],
        'leader_n_objects': wm_leader_raw['ctrl_bg_n_objects'],
    }

    # Kinematics JSD on the CAT-controlled adversary (matched common validity mask)
    common_jsd_mask = ctrl_step_mask[1:] & np.stack(masks[1:]) & log_val
    sim_ctrl_hists = compute_kinematics_histograms(speed_rec, common_jsd_mask, dt=0.1)
    log_bg_hists = compute_kinematics_histograms(log_sp, common_jsd_mask, dt=0.1)

    _, x_end, y_end, *_ = extract_sdc_state(state)
    s_end = float(frame.xy_to_frenet(np.array([x_end, y_end]))[0])
    progress_m = float(s_end - s_start)
    goal_reached = bool(progress_m >= target_prog)
    wm_safe = (not bool(any(ego_coll))) and (not bool(any(ego_off))) and (wm_ego['wrong_way'] == 0.0)

    if ego_planner == 'oracle':
        oracle_res = classify_oracle_episode({
            'strict_safe_count': strict_safe,
            'used_relax': used_relax,
            'used_fallback': used_fallback,
            'kin_violated': kin_viol,
            'ego_collision': ego_coll,
            'ego_offroad': ego_off,
            'partner_violation': partner_viol,
            'partner_ids': partner_ids,
            'min_ego_clearance_m': clearances,
            'oracle_step_ms': ego_plan_ms,
            'progress_m': progress_m,
            'target_progress_m': target_prog,
        })
    else:
        oracle_res = {
            'outcome': 'IDM_SAFE_REACHED' if (wm_safe and goal_reached) else ('IDM_TIMEOUT' if wm_safe else 'IDM_UNSAFE'),
            'solved': bool(wm_safe and goal_reached),
            'fail_step': None,
            'partner_id': None,
            'strict_feasible_rate': 0.0,
            'relax_rate': 0.0,
            'fallback_rate': 0.0,
            'min_ego_clearance_m': float(min(clearances)) if clearances else 50.0,
            'risk_hit': bool((min(clearances) < 2.0) if clearances else False),
        }

    return {
        'status': 'OK',
        'code_version': 'cat-official-densetnt',
        'config_hash': config_hash,
        'shard': shard,
        'scenario_id': scenario_id,
        'seed': int(seed),
        'group_name': 'cat_densetnt_official',
        'ego_planner': ego_planner,
        'backbone': 'CAT-DenseTNT',
        'mode': 'cat_resample',
        'alpha': 0.0,
        'adv_idx': int(adv_idx),
        'adv_is_ooi': bool(adv_is_ooi),
        'cat_coll_mode_found': bool(cat_coll_mode_found),
        'cat_used_fallback_log': bool(cat_used_fallback_log),
        'wm_ego_collision': bool(any(ego_coll)),
        'wm_ego_offroad': bool(any(ego_off)),
        'wm_ego_wrong_way': float(wm_ego['wrong_way']),
        'wm_ego_kin_infeas': float(wm_ego['kinematic_infeasibility']),
        'wm_ego_safe': bool(wm_safe),
        'wm_min_ego_clearance_m': float(min(clearances)) if clearances else 50.0,
        'wm_risk_hit': bool((min(clearances) < 2.0) if clearances else False),
        'ego_progress_m': progress_m,
        'log_ego_progress_m': float(log_ego_progress_m),
        'target_progress_m': float(target_prog),
        'ego_goal_reached': goal_reached,
        'wm_episode_success': bool(wm_safe and goal_reached),
        'all_bg_collision': float(wm_all_bg['collision']),
        'all_bg_offroad': float(wm_all_bg['offroad']),
        'all_bg_wrong_way': float(wm_all_bg['wrong_way']),
        'all_bg_kin_infeas': float(wm_all_bg['kinematic_infeasibility']),
        'ctrl_bg_obj_collision': float(wm_ctrl_bg_obj['collision']),
        'ctrl_bg_obj_offroad': float(wm_ctrl_bg_obj['offroad']),
        'ctrl_bg_obj_kin_infeas': float(wm_ctrl_bg_obj['kinematic_infeasibility']),
        **wm_ctrl_bg_win,
        **wm_leader_win,
        'oracle_outcome': oracle_res['outcome'],
        'oracle_solved': bool(oracle_res['solved']),
        'fail_step': oracle_res['fail_step'],
        'partner_id': oracle_res['partner_id'],
        'oracle_strict_feasible_rate': float(oracle_res['strict_feasible_rate']),
        'oracle_relax_rate': float(oracle_res['relax_rate']),
        'oracle_fallback_rate': float(oracle_res['fallback_rate']),
        'oracle_sdf_ooc_rate': float(np.mean(oracle_ooc)) if oracle_ooc else 0.0,
        'corridor_infeasible_rate': 0.0,
        'sample_ms_per_replan': float(cat_gen_ms),
        'guidance_ms_per_replan': 0.0,
        'guidance_ms_p50': 0.0,
        'guidance_ms_p95': 0.0,
        'ego_plan_ms_per_step': float(np.mean(ego_plan_ms)) if ego_plan_ms else 0.0,
        'e2e_ms_per_step': float(total_e2e_ms / max(n_steps, 1)),
        'peak_vram_mib': peak_vram_mib,
        'jsd_mask_mode': 'common_sim_log_valid',
        'sim_bg_hists': sim_ctrl_hists,
        'log_bg_hists': log_bg_hists,
    }


def main():
    ap = argparse.ArgumentParser(description='Official CAT (CoRL 2023) external baseline evaluator')
    ap.add_argument('--tfrecord-dir', type=Path, default=Path('./data/womd/tfrecord/validation'))
    ap.add_argument('--id-json', type=Path, default=ROOT / 'splits/val_300_interactive_ids.json')
    ap.add_argument('--num-scenes', type=int, default=300)
    ap.add_argument('--ego-planners', default='oracle,idm')
    ap.add_argument('--oracle-candidates', type=int, default=120)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cat-ckpt', type=Path, default=CAT_ROOT / 'advgen/pretrained/densetnt.bin')
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / 'results.jsonl'
    planners = [p.strip() for p in args.ego_planners.split(',') if p.strip()]

    sel = json.load(args.id_json.open('r', encoding='utf-8'))['selected'][:args.num_scenes]
    shard_to_ids: dict[str, list[str]] = {}
    for item in sel:
        shard_to_ids.setdefault(item['shard'], []).append(item['scenario_id'])

    config_hash = hashlib.sha256(
        json.dumps({'model': 'cat_densetnt', 'seed': args.seed, 'oracle_candidates': args.oracle_candidates}, sort_keys=True).encode()
    ).hexdigest()[:12]
    done = load_completed_keys(jsonl_path)

    cat_model, cat_args = load_cat_model(args.cat_ckpt, device='cuda')
    env = WaymaxEnvironment(
        dynamics_model=dynamics.StateDynamics(),
        config=EnvironmentConfig(
            controlled_object=ObjectType.VALID,
            max_num_objects=64,
            allow_new_objects_after_warmup=True,
        ),
    )
    def _active(st):
        return st.current_sim_trajectory.valid[..., 0]
    ego_idm_fn = jax.jit(
        agents.IDMRoutePolicy(is_controlled_func=lambda st: st.object_metadata.is_sdc & _active(st)).select_action
    )

    total_target = len(sel) * len(planners)
    done_cnt = 0
    t_all0 = time.perf_counter()

    with jsonl_path.open('a', encoding='utf-8') as fout:
        for shard, id_list in shard_to_ids.items():
            wanted = set(id_list)
            tfrec = resolve_shard_path(args.tfrecord_dir, shard)
            ds_cfg = DatasetConfig(
                path=str(tfrec),
                max_num_rg_points=30000,
                data_format=DataFormat.TFRECORD,
                max_num_objects=64,
                batch_dims=(),
                repeat=1,
            )
            found = 0
            for sid_raw, sc in create_iter(ds_cfg):
                sid = sid_raw.decode('utf-8') if isinstance(sid_raw, bytes) else str(sid_raw)
                if sid not in wanted:
                    continue
                found += 1
                need = [pl for pl in planners if (sid, 'cat_densetnt_official', pl, config_hash) not in done]
                if not need:
                    done_cnt += len(planners)
                    if found >= len(wanted):
                        break
                    continue

                state0 = env.reset(sc)
                sdf_cpu = RoadGraphSDF(state0, device='cpu')
                frame = LocalFrenetFrame.from_state(state0, min_length=120.0)

                for pl in need:
                    row = run_cat_episode(
                        env=env,
                        scenario=sc,
                        scenario_id=sid,
                        shard=shard,
                        sdf_cpu=sdf_cpu,
                        frame=frame,
                        ego_planner=pl,
                        cat_model=cat_model,
                        cat_args=cat_args,
                        ego_idm_fn=ego_idm_fn,
                        seed=args.seed,
                        oracle_candidates=args.oracle_candidates,
                        config_hash=config_hash,
                    )
                    fout.write(json.dumps(row) + '\n')
                    fout.flush()
                    os.fsync(fout.fileno())
                    done.add((sid, 'cat_densetnt_official', pl, config_hash))
                    done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == total_target:
                    el = time.perf_counter() - t_all0
                    print(f'[CAT] {done_cnt}/{total_target} done | elapsed={el:.1f}s ({el/max(done_cnt,1):.2f}s/ep)', flush=True)
                if found >= len(wanted):
                    break

    # Quick summary print
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    for pl in planners:
        sub = [r for r in rows if r['ego_planner'] == pl]
        n = len(sub)
        if n == 0:
            continue
        coll = np.mean([r['wm_ego_collision'] for r in sub]) * 100
        safe = np.mean([r['wm_ego_safe'] for r in sub]) * 100
        solv = np.mean([r['oracle_solved'] for r in sub]) * 100
        risk = np.mean([r['wm_risk_hit'] for r in sub]) * 100
        rs = np.mean([r['wm_risk_hit'] and r['oracle_solved'] for r in sub]) * 100
        unsolv = sum(r['oracle_outcome'] == 'FAIL_ORACLE_UNSOLVABLE' for r in sub)
        ldr_bg = np.mean([r['leader_win_collision'] for r in sub]) * 100
        ldr_off = np.mean([r['leader_win_offroad'] for r in sub]) * 100
        atk = np.mean([r['cat_coll_mode_found'] for r in sub]) * 100
        gen_ms = np.mean([r['sample_ms_per_replan'] for r in sub])
        print(
            f'SUMMARY [{pl}] N={n} | Risk={risk:.1f}% | Solv={solv:.1f}% | Risk&Solv={rs:.1f}% | '
            f'EgoColl={coll:.1f}% | Safe={safe:.1f}% | Unsolv={unsolv} | Ldr-BG={ldr_bg:.1f}% | '
            f'Ldr-Off={ldr_off:.1f}% | CAT_hit_mode={atk:.1f}% | gen_ms={gen_ms:.1f}ms',
            flush=True,
        )


if __name__ == '__main__':
    main()
