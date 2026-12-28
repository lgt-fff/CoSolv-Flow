#!/usr/bin/env python3
"""Production Step 5 Multi-Shard Closed-Loop Evaluator (300-Scene Formal Suite & Ablations).

Addresses all P0/P1/P2 items from Step 5 pre-evaluation audit:
  - P0-1/P0-2: Uses upgraded CoSolvGuidance (two-stage bg risk aggregation, explicit corridor_infeasible)
    and upgraded generate_corridors (valid_mask strictly all-False when infeasible).
  - P0-3: Primary safety judge = Waymax native metrics (overlap, offroad, wrong_way, kin_infeas, min_clr);
    Nested FrenetMPCOracle = solvability diagnostic; Independent external ego planner = Waymax native
    IDMRoutePolicy (`--ego-planners oracle,idm`) for zero-shared-geometry cross-validation!
  - P1-1/P1-2/P1-3: Supports configurable `--guide-start-k` (0/2/4) and `--passive-refresh-stride` (1/2/4/0),
    single-pass clearance graph, and per-replan `p50 / p95 guidance_ms`.
  - P1-4/P2-3: Multi-shard streaming across `val_300_interactive_ids.json`, per-scene immediate JSONL flush
    + fsync, automatic resume skipping completed `(scenario_id, group_name, ego_planner)` keys.
  - P1-5: Per-object per-step `controlled_mask` splitting background risk into:
      `all_bg_*`, `ctrl_bg_obj_*` (ever-controlled objects), `ctrl_bg_win_*` (strictly inside controlled
      time window), `ctrl_bg_pre_collision`, `ctrl_bg_delta_collision`, and `ctrl_bg_exposure_steps_mean`.
  - P1-8: Full 7-group main table matrix INCLUDING `VBD-DDPM-50`, `VBD-DDIM-8`, `CFM-x1-Euler-8`,
    `hard_coll`, `soft_penalty`, `cosolv_cbf`, and cross-backbone `VBD-DDIM-8 + cosolv_cbf`, with paired
    identical initial noise `x_0` per `(scenario_id, replan_t)`.
  - P1-9: Exports compact speed/accel/jerk histograms (plus Log-Replay reference) per scene so
    `analyze_step5_results.py` computes paired Bootstrap 95% CI, paired significance tests, high-conflict
    stratification, and exact Jensen-Shannon Divergence (JSD) realism metrics.
  - P2-4: Logs shard load time, first JAX/PyTorch JIT compile time, per-scene peak VRAM (MiB), and retries.
"""
from __future__ import annotations

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# CRITICAL: Always import torch BEFORE tensorflow/jax on Linux cu124 + tf-cpu 2.17
import torch
import matplotlib
matplotlib.use('Agg')
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import jax
jax.config.update('jax_platform_name', 'cpu')
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'VBD'), str(ROOT / 'scripts')]

from waymax import agents, dynamics
from waymax.config import DataFormat, DatasetConfig, EnvironmentConfig, ObjectType

from vbd.data.dataset import WaymaxTestDataset
from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.sim_actor import VBDTest, sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment

from cosolv.corridors import generate_corridors
from cosolv.ddim_sampler import sample_ddim
from cosolv.flow_model import CoSolvFlow
from cosolv.geometry import LocalFrenetFrame, RoadGraphSDF, extract_sdc_state
from cosolv.guidance import CoSolvGuidance, select_leader_agents
from cosolv.mpc_oracle import FrenetMPCOracle, classify_oracle_episode
from eval_waymax_baselines import (
    DIAGNOSTIC_IDS,
    N_SIM_AGENTS,
    compute_step_metrics,
    current_valid,
    prepare_scene,
    restore_background,
)
from eval_step4_local_smoke import (
    calculate_group_metrics,
    check_partner_violation,
    compute_ego_min_clearance,
)

# Histogram bins for realism JSD (matches paper kinematics ranges)
SPEED_BINS = np.linspace(0.0, 35.0, 21, dtype=np.float64)
ACCEL_BINS = np.linspace(-8.0, 6.0, 21, dtype=np.float64)
JERK_BINS = np.linspace(0.0, 15.0, 21, dtype=np.float64)


def get_code_version() -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out:
            return out
    except Exception:
        pass
    h = hashlib.sha256()
    for rel in ('cosolv/guidance.py', 'cosolv/corridors.py', 'cosolv/geometry.py',
                'cosolv/mpc_oracle.py', 'cosolv/flow_model.py', 'cosolv/ddim_sampler.py'):
        p = ROOT / rel
        if p.exists():
            h.update(p.read_bytes())
    return 'sha-' + h.hexdigest()[:10]


def calculate_window_bg_metrics(
    frames: list[dict],
    masks: list[np.ndarray],
    ctrl_step_mask: np.ndarray,
    ego_idx: int,
) -> dict[str, float]:
    """P1-5: Strictly separate pre-control vs controlled-window background risk using [T+1, N_obj] mask."""
    valid = np.stack(masks).copy()  # [T+1, N_obj]
    valid[:, ego_idx] = False
    ctrl_mask = ctrl_step_mask.copy()
    ctrl_mask[:, ego_idx] = False
    ever_ctrl = ctrl_mask[1:].any(axis=0)  # [N_obj]

    ov = np.stack([np.asarray(m['overlap'].value) for m in frames])
    ov_v = valid & np.stack([np.asarray(m['overlap'].valid) for m in frames])
    off = np.stack([np.asarray(m['offroad'].value) for m in frames])
    off_v = valid & np.stack([np.asarray(m['offroad'].valid) for m in frames])
    kin = np.stack([np.asarray(m['kinematic_infeasibility'].value) for m in frames])
    kin_v = valid & np.stack([np.asarray(m['kinematic_infeasibility'].valid) for m in frames])

    win_coll_scores, pre_coll_scores = [], []
    win_off_scores, win_kin_scores = [], []
    win_step_coll_hits, win_step_total = 0, 0
    win_step_off_hits = 0
    exposure_steps = []

    for obj in np.flatnonzero(ever_ctrl):
        # Skip initial pre-existing overlap/offroad streak at first valid frame (same convention as Waymax)
        first_valid = int(np.flatnonzero(valid[:, obj])[0]) if valid[:, obj].any() else 0
        ov_clean_start = first_valid
        while ov_clean_start < len(valid) and ov_v[ov_clean_start, obj] and ov[ov_clean_start, obj] > 0:
            ov_clean_start += 1
        off_clean_start = first_valid
        while off_clean_start < len(valid) and off_v[off_clean_start, obj] and off[off_clean_start, obj] > 0:
            off_clean_start += 1

        ctrl_steps = np.flatnonzero(ctrl_mask[1:, obj]) + 1
        if len(ctrl_steps) == 0:
            continue
        exposure_steps.append(int(len(ctrl_steps)))
        first_ctrl = int(ctrl_steps[0])

        # Controlled window overlap/offroad (ignoring pre-existing initial streak)
        ov_win_idx = ctrl_steps[(ctrl_steps >= ov_clean_start) & ov_v[ctrl_steps, obj]]
        off_win_idx = ctrl_steps[(ctrl_steps >= off_clean_start) & off_v[ctrl_steps, obj]]
        kin_win_idx = ctrl_steps[kin_v[ctrl_steps, obj]]

        if len(ov_win_idx):
            hits = (ov[ov_win_idx, obj] > 0)
            win_coll_scores.append(float(hits.any()))
            win_step_coll_hits += int(hits.sum())
            win_step_total += int(len(ov_win_idx))
        if len(off_win_idx):
            hits_o = (off[off_win_idx, obj] > 0)
            win_off_scores.append(float(hits_o.any()))
            win_step_off_hits += int(hits_o.sum())
        if len(kin_win_idx):
            win_kin_scores.append(float(kin[kin_win_idx, obj].mean(dtype=np.float64)))

        # Pre-control window (steps strictly after t=0 and before first_ctrl)
        pre_steps = np.arange(max(1, ov_clean_start), first_ctrl, dtype=np.int64)
        pre_steps = pre_steps[ov_v[pre_steps, obj]] if len(pre_steps) else pre_steps
        if len(pre_steps):
            pre_coll_scores.append(float((ov[pre_steps, obj] > 0).any()))

    win_coll = float(np.mean(win_coll_scores)) if win_coll_scores else 0.0
    pre_coll = float(np.mean(pre_coll_scores)) if pre_coll_scores else 0.0
    return {
        'ctrl_bg_win_collision': win_coll,
        'ctrl_bg_win_offroad': float(np.mean(win_off_scores)) if win_off_scores else 0.0,
        'ctrl_bg_win_kin_infeas': float(np.mean(win_kin_scores)) if win_kin_scores else 0.0,
        'ctrl_bg_win_step_collision_rate': float(win_step_coll_hits / max(win_step_total, 1)),
        'ctrl_bg_win_step_offroad_rate': float(win_step_off_hits / max(win_step_total, 1)),
        'ctrl_bg_pre_collision': pre_coll,
        'ctrl_bg_delta_collision': float(win_coll - pre_coll),
        'ctrl_bg_exposure_steps_mean': float(np.mean(exposure_steps)) if exposure_steps else 0.0,
        'ctrl_bg_n_objects': int(len(exposure_steps)),
    }


def compute_kinematics_histograms(
    speed_seq: np.ndarray,
    valid_mask: np.ndarray,
    dt: float = 0.1,
) -> dict[str, list[int]]:
    """Compute compact 20-bin histograms of speed, accel, jerk over valid [T, N] entries."""
    T, N = speed_seq.shape
    sp_vals = speed_seq[valid_mask]
    acc_vals, jrk_vals = [], []
    for j in range(N):
        v_j = speed_seq[:, j]
        m_j = valid_mask[:, j]
        if m_j.sum() < 2:
            continue
        pair_m = m_j[:-1] & m_j[1:]
        if pair_m.any():
            a_j = (v_j[1:] - v_j[:-1]) / dt
            acc_vals.append(a_j[pair_m])
            if len(a_j) >= 2:
                trip_m = pair_m[:-1] & pair_m[1:]
                if trip_m.any():
                    j_j = np.abs(a_j[1:] - a_j[:-1]) / dt
                    jrk_vals.append(j_j[trip_m])

    h_sp, _ = np.histogram(np.clip(sp_vals, SPEED_BINS[0], SPEED_BINS[-1]), bins=SPEED_BINS) if len(sp_vals) else (np.zeros(20, dtype=np.int64), SPEED_BINS)
    acc_cat = np.concatenate(acc_vals) if acc_vals else np.empty(0, dtype=np.float64)
    jrk_cat = np.concatenate(jrk_vals) if jrk_vals else np.empty(0, dtype=np.float64)
    h_ac, _ = np.histogram(np.clip(acc_cat, ACCEL_BINS[0], ACCEL_BINS[-1]), bins=ACCEL_BINS) if len(acc_cat) else (np.zeros(20, dtype=np.int64), ACCEL_BINS)
    h_jk, _ = np.histogram(np.clip(jrk_cat, JERK_BINS[0], JERK_BINS[-1]), bins=JERK_BINS) if len(jrk_cat) else (np.zeros(20, dtype=np.int64), JERK_BINS)
    return {
        'speed_hist': [int(x) for x in h_sp],
        'accel_hist': [int(x) for x in h_ac],
        'jerk_hist': [int(x) for x in h_jk],
    }


def extract_log_replay_reference(
    scenario, frame: LocalFrenetFrame, ego_idx: int, start_t: int, n_steps: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute real Log-Replay ego progress (m) and raw [T, N] logged bg speed & validity for matched-mask JSD."""
    log = scenario.log_trajectory
    xs = np.asarray(log.x, dtype=np.float64)
    ys = np.asarray(log.y, dtype=np.float64)
    vx = np.asarray(log.vel_x, dtype=np.float64)
    vy = np.asarray(log.vel_y, dtype=np.float64)
    val = np.asarray(log.valid, dtype=bool)
    t_end = min(xs.shape[1] - 1, start_t + n_steps)

    # Real logged ego Frenet progress
    if val[ego_idx, start_t] and val[ego_idx, t_end]:
        s0 = float(frame.xy_to_frenet(np.array([xs[ego_idx, start_t], ys[ego_idx, start_t]]))[0])
        s1 = float(frame.xy_to_frenet(np.array([xs[ego_idx, t_end], ys[ego_idx, t_end]]))[0])
        log_prog = max(0.0, s1 - s0)
    else:
        log_prog = 0.0

    # Raw logged background speed & validity aligned to sim steps [0..n_steps-1] -> log [start_t+1..t_end]
    n_obj = xs.shape[0]
    log_sp = np.zeros((n_steps, n_obj), dtype=np.float64)
    log_val = np.zeros((n_steps, n_obj), dtype=bool)
    t_len = max(0, t_end - start_t)
    if t_len > 0:
        log_sp[:t_len] = np.hypot(vx[:, start_t + 1:t_end + 1], vy[:, start_t + 1:t_end + 1]).T
        log_val[:t_len] = val[:, start_t + 1:t_end + 1].T
        log_val[:, ego_idx] = False
    return log_prog, log_sp, log_val


def build_group_specs(
    suite: str,
    alpha: float,
    alphas: list[float],
    guide_start_k: int,
    refresh_stride: int,
    eta: float,
    inner_steps: int = 3,
) -> list[dict[str, Any]]:
    if suite == 'main7':
        return [
            {'group_name': 'vbd_ddpm50_unguided', 'backbone': 'VBD-DDPM-50', 'mode': 'unguided', 'alpha': 0.0, 'guide_start_k': 0, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': 'vbd_ddim8_unguided', 'backbone': 'VBD-DDIM-8', 'mode': 'unguided', 'alpha': 0.0, 'guide_start_k': 0, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': 'cfm_e8_unguided', 'backbone': 'CFM-x1-Euler-8', 'mode': 'unguided', 'alpha': 0.0, 'guide_start_k': 0, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': f'cfm_e8_hard_coll_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'hard_coll', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': f'cfm_e8_soft_penalty_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'soft_penalty', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': f'cfm_e8_cosolv_cbf_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': f'vbd_ddim8_cosolv_cbf_a{alpha:g}', 'backbone': 'VBD-DDIM-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps},
        ]
    if suite == 'alpha_sweep':
        specs = [
            {'group_name': 'cfm_e8_unguided', 'backbone': 'CFM-x1-Euler-8', 'mode': 'unguided', 'alpha': 0.0, 'guide_start_k': 0, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps},
        ]
        for a in alphas:
            specs.append({'group_name': f'cfm_e8_cosolv_cbf_a{a:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': a, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps})
            specs.append({'group_name': f'cfm_e8_soft_penalty_a{a:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'soft_penalty', 'alpha': a, 'guide_start_k': guide_start_k, 'refresh_stride': refresh_stride, 'eta': eta, 'inner_steps': inner_steps})
        return specs
    if suite == 'ablation':
        specs = [
            # Pure protective mode (alpha=0.0): zero adversarial push, safety-corridor guard only
            {'group_name': 'cfm_e8_cosolv_cbf_protect_a0', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': 0.0, 'guide_start_k': guide_start_k, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps},
            # Ultra-fast Euler-4 backbone (unguided & guided)
            {'group_name': 'cfm_e4_unguided', 'backbone': 'CFM-x1-Euler-4', 'mode': 'unguided', 'alpha': 0.0, 'guide_start_k': 0, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps},
            {'group_name': f'cfm_e4_cosolv_cbf_a{alpha:g}', 'backbone': 'CFM-x1-Euler-4', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': min(guide_start_k, 2), 'refresh_stride': 1, 'eta': eta, 'inner_steps': min(inner_steps, 2)},
            # Fast latency-optimized Euler-8 guidance config: gsk=4, inner=2, rs=2 (8 autograd passes)
            {'group_name': f'cfm_e8_cosolv_cbf_fast_gsk4_in2_rs2_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': 4, 'refresh_stride': 2, 'eta': eta, 'inner_steps': 2},
        ]
        for gsk in (0, 2, 4):
            specs.append({'group_name': f'cfm_e8_cosolv_cbf_gsk{gsk}_rs1_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': gsk, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps})
        for rs in (2, 0):
            specs.append({'group_name': f'cfm_e8_cosolv_cbf_gsk{guide_start_k}_rs{rs}_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': rs, 'eta': eta, 'inner_steps': inner_steps})
        specs.append({'group_name': f'cfm_e8_single_feas_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'single_feas', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps})
        specs.append({'group_name': f'cfm_e8_cosolv_cbf_sel_attn_a{alpha:g}', 'backbone': 'CFM-x1-Euler-8', 'mode': 'cosolv_cbf', 'alpha': alpha, 'guide_start_k': guide_start_k, 'refresh_stride': 1, 'eta': eta, 'inner_steps': inner_steps, 'selector': 'attention'})
        return specs
    raise ValueError(f'Unknown suite: {suite}')


def compute_config_hash(
    spec: dict[str, Any],
    guide_hparams: dict[str, Any],
    replan: int,
    oracle_candidates: int,
    seed: int,
    ckpt_path: str | Path,
) -> str:
    """Deterministic 12-char SHA-256 hash of all run hyperparameters + checkpoint identity."""
    p = Path(ckpt_path)
    ckpt_sig = {'name': p.name, 'size': int(p.stat().st_size) if p.exists() else -1}
    payload = {
        'backbone': str(spec['backbone']),
        'mode': str(spec['mode']),
        'alpha': float(spec['alpha']),
        'eta': float(spec['eta']),
        'guide_start_k': int(spec['guide_start_k']),
        'refresh_stride': int(spec['refresh_stride']),
        'inner_steps': int(spec.get('inner_steps', guide_hparams.get('inner_steps', 3))),
        'w_bg_coll': float(guide_hparams.get('w_bg_coll', 2.5)),
        'w_bg_offroad': float(guide_hparams.get('w_bg_offroad', 2.5)),
        'bg_alpha_scale': float(guide_hparams.get('bg_alpha_scale', 0.5)),
        'd_safe': float(guide_hparams.get('d_safe', 1.2)),
        'delta_max': float(guide_hparams.get('delta_max', 0.8)),
        'selector': str(spec.get('selector', guide_hparams.get('selector', 'corridor_attn'))),
        'replan': int(replan),
        'oracle_candidates': int(oracle_candidates),
        'seed': int(seed),
        'ckpt': ckpt_sig,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:12]


def run_episode(
    env,
    scenario,
    scenario_id: str,
    shard: str,
    dataset,
    sdf_cpu: RoadGraphSDF,
    sdf_gpu: RoadGraphSDF,
    frame: LocalFrenetFrame,
    spec: dict[str, Any],
    ego_planner: str,
    cfm,
    vbd,
    ego_idm_fn,
    replan: int,
    seed: int,
    oracle_candidates: int = 120,
    code_version: str = '',
    guide_hparams: dict[str, Any] | None = None,
    config_hash: str = '',
) -> dict[str, Any]:
    """Run one deterministic closed-loop episode with paired noise, Waymax primary judge & full telemetry."""
    set_seed(seed)
    ghp = guide_hparams or {}
    state = env.reset(scenario)
    start_t = int(state.timestep)
    ego_idx, x_start, y_start, _, vx0, vy0, *_ = extract_sdc_state(state)
    s_start = float(frame.xy_to_frenet(np.array([x_start, y_start]))[0])
    n_steps = int(state.remaining_timesteps)
    n_obj = len(current_valid(state))

    log_ego_progress_m, log_sp, log_val = extract_log_replay_reference(scenario, frame, ego_idx, start_t, n_steps)
    target_prog = 0.0 if log_ego_progress_m < 1.0 else min(5.0, 0.3 * log_ego_progress_m)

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

    pure_sample_ms, guidance_ms_replan = [], []
    h_before_list, h_after_list, delta_m_list = [], [], []
    proj_active_list, proj_feas_list, proj_infeas_list, proj_infeas_step_list, clip_active_list = [], [], [], [], []
    lin_before_list, lin_after_list, gnorm_list = [], [], []
    corr_infeas_list, corr_fallback_viol_list, n_valid_corr_list = [], [], []
    min_bg_clr_list, max_bg_off_list, guide_sdf_ooc_list = [], [], []

    backbone = spec['backbone']
    mode = spec['mode']
    alpha = float(spec['alpha'])
    guide_start_k = int(spec['guide_start_k'])
    refresh_stride = int(spec['refresh_stride'])
    eta = float(spec['eta'])
    inner_steps = int(spec.get('inner_steps', ghp.get('inner_steps', 3)))
    w_bg_coll = float(ghp.get('w_bg_coll', 2.5))
    w_bg_offroad = float(ghp.get('w_bg_offroad', 2.5))
    bg_alpha_scale = float(ghp.get('bg_alpha_scale', 0.5))
    d_safe = float(ghp.get('d_safe', 1.2))
    delta_max = float(ghp.get('delta_max', 0.8))
    selector = str(spec.get('selector', ghp.get('selector', 'corridor_attn')))
    model = cfm if backbone.startswith('CFM') else vbd

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    plan = None
    ids = None
    active_leader_waymax_ids: list[int] = []
    replan_seq = 0
    t_loop0 = time.perf_counter()

    for t in range(n_steps):
        if t % replan == 0:
            replan_seq += 1
            batch, ids = prepare_scene(dataset, state)
            ego_slot = int(np.flatnonzero(ids == ego_idx)[0])
            corr = generate_corridors(state, frame, sdf_cpu, horizon_steps=40)
            corr_infeas_list.append(float(corr['corridor_infeasible']))
            corr_fallback_viol_list.append(float(corr['fallback_violation']))
            n_valid_corr_list.append(int(corr['valid_mask'].sum()))

            guide = None
            if mode != 'unguided':
                guide = CoSolvGuidance(
                    sdf=sdf_gpu,
                    corridors=corr,
                    ego_slot=ego_slot,
                    mode=mode,
                    alpha=alpha,
                    k_ag=2,
                    inner_steps=inner_steps,
                    eta=eta,
                    rho=0.05,
                    d_safe=d_safe,
                    delta_max=delta_max,
                    w_bg_coll=w_bg_coll,
                    w_bg_offroad=w_bg_offroad,
                    bg_alpha_scale=bg_alpha_scale,
                    selector=selector,
                    passive_refresh_stride=refresh_stride,
                    scene_id=scenario_id,
                    replan_id=replan_seq,
                )

            # Paired deterministic initial noise x_0 keyed by (seed, replan_seq) across ALL methods!
            gen = torch.Generator(device=model.device)
            gen.manual_seed(int(seed) * 1009 + replan_seq)
            x0 = torch.randn((1, N_SIM_AGENTS, 40, 2), generator=gen, device=model.device)

            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            ts0 = time.perf_counter()
            if backbone == 'CFM-x1-Euler-8':
                pred = model.sample_ode(
                    batch, ode_steps=8, solver='euler', x_0=x0,
                    return_attn=True, guide_fn=guide, guide_start_k=guide_start_k,
                )
            elif backbone == 'CFM-x1-Euler-4':
                pred = model.sample_ode(
                    batch, ode_steps=4, solver='euler', x_0=x0,
                    return_attn=True, guide_fn=guide, guide_start_k=guide_start_k,
                )
            elif backbone == 'VBD-DDIM-8':
                pred = sample_ddim(
                    model, batch, ddim_steps=8, eta=0.0, x_t=x0,
                    return_attn=True, guide_fn=guide, guide_start_k=guide_start_k,
                )
            elif backbone == 'VBD-DDPM-50':
                if guide is not None:
                    raise ValueError('VBD-DDPM-50 main baseline is unguided; use VBD-DDIM-8 for guided cross-backbone.')
                pred = model.sample_denoiser(batch, num_samples=1, x_t=x0, use_tqdm=False, save_history=False)
            else:
                raise ValueError(f'Unknown backbone: {backbone}')
            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            total_gen_ms = (time.perf_counter() - ts0) * 1000.0

            plan = pred['denoised_trajs'][0].detach().cpu().numpy()
            if guide is not None and guide.diagnostics:
                last_slots = guide.diagnostics[-1].get('leader_ids', [])
                active_leader_waymax_ids = [int(ids[s]) for s in last_slots if 0 <= int(s) < len(ids)]
                g_ms = float(sum(d['guidance_ms'] for d in guide.diagnostics))
                guidance_ms_replan.append(g_ms)
                pure_sample_ms.append(max(0.0, total_gen_ms - g_ms))
                h_before_list.append(float(guide.diagnostics[0]['h_before']))
                h_after_list.append(float(guide.diagnostics[-1]['h_after']))
                delta_m_list.append(float(np.mean([d['guided_delta_m'] for d in guide.diagnostics])))
                proj_active_list.append(float(any(d['proj_active'] for d in guide.diagnostics)))
                proj_feas_list.append(float(all(d['proj_feasible_after_clip'] for d in guide.diagnostics)))
                proj_infeas_list.append(float(any(d['proj_infeasible'] for d in guide.diagnostics)))
                proj_infeas_step_list.extend(float(d['proj_infeasible']) for d in guide.diagnostics)
                clip_active_list.append(float(any(d['clip_active'] for d in guide.diagnostics)))
                lin_before_list.append(float(np.mean([d['lin_resid_before'] for d in guide.diagnostics])))
                lin_after_list.append(float(np.mean([d['lin_resid_after'] for d in guide.diagnostics])))
                gnorm_list.append(float(np.mean([d['g_h_norm'] for d in guide.diagnostics])))
                min_bg_clr_list.append(float(min(d['min_bg_clr_m'] for d in guide.diagnostics)))
                max_bg_off_list.append(float(max(d['max_bg_offroad_m'] for d in guide.diagnostics)))
                guide_sdf_ooc_list.append(float(any(d['sdf_out_of_crop'] for d in guide.diagnostics)))
            else:
                # Step 5.6 P0: Fair read-only counterfactual leader selection for unguided runs (zero grad, untimed!)
                with torch.no_grad():
                    ro_ctx = {
                        'agents': batch['agents_history'].to(model.device),
                        'agents_type': batch['agents_type'].to(model.device),
                        'last_self_attn': pred.get('last_self_attn'),
                    }
                    c_trajs_t = torch.as_tensor(corr['trajs'], device=model.device, dtype=torch.float32)
                    c_val_t = torch.as_tensor(corr['valid_mask'], device=model.device, dtype=torch.bool)
                    v_idx = torch.nonzero(c_val_t, as_tuple=False).reshape(-1)
                    if v_idx.numel() > 0:
                        sel_c = c_trajs_t[v_idx]
                    else:
                        fb = int(corr['fallback_idx']) if corr.get('fallback_idx') is not None else 0
                        sel_c = c_trajs_t[fb:fb + 1]
                    ro_slots = select_leader_agents(
                        ro_ctx, ego_slot=ego_slot, selector=selector, k_ag=2,
                        agents_len=N_SIM_AGENTS, corr_trajs=sel_c,
                    ).detach().cpu().tolist()
                active_leader_waymax_ids = [int(ids[s]) for s in ro_slots if 0 <= int(s) < len(ids)]
                guidance_ms_replan.append(0.0)
                pure_sample_ms.append(total_gen_ms)

        # Ego step: either independent FrenetMPCOracle OR completely external Waymax native IDM!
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
        sdc_mask = np.asarray(state.object_metadata.is_sdc, dtype=bool)
        keep = curr_v[ids] & (~sdc_mask[ids])
        active = ids[keep]
        if len(active):
            ctrl_step_mask[t + 1, active] = True
            if active_leader_waymax_ids:
                active_set = set(int(a) for a in active)
                for lid in active_leader_waymax_ids:
                    if lid in active_set and lid != ego_idx:
                        leader_step_mask[t + 1, lid] = True

        bg_act = sample_to_action(plan[:len(ids)][keep, t % replan], np.ones(len(active), bool), active, len(curr_v))
        controlled = bg_act.is_controlled | ego_out.is_controlled
        ns = env.step_sim_agent(state, [bg_act, ego_out])
        state = restore_background(ns, controlled)

        # Record speeds for JSD realism histograms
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

    total_e2e_ms = (time.perf_counter() - t_loop0) * 1000.0
    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    # P0-3: Primary Safety Judge = Waymax native metrics across ego, all_bg, and ctrl_bg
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

    # Step 6 GPT audit fix: strictly matched (t, obj) common validity mask for BOTH sim & Log-Replay realism JSD!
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

    g_arr = np.asarray(guidance_ms_replan, dtype=np.float64) if guidance_ms_replan else np.zeros(1)
    row = {
        'status': 'OK',
        'code_version': code_version,
        'config_hash': config_hash,
        'shard': shard,
        'scenario_id': scenario_id,
        'seed': int(seed),
        'group_name': spec['group_name'],
        'ego_planner': ego_planner,
        'backbone': backbone,
        'mode': mode,
        'alpha': alpha,
        'guide_start_k': guide_start_k,
        'passive_refresh_stride': refresh_stride,
        'inner_steps': inner_steps,
        'w_bg_coll': w_bg_coll,
        'w_bg_offroad': w_bg_offroad,
        'bg_alpha_scale': bg_alpha_scale,
        'd_safe': d_safe,
        'delta_max': delta_max,
        'replan': int(replan),
        # --- Primary Waymax Native Safety Judge (P0-3) ---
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
        # --- Background Safety: All vs Object-Level vs Controlled-Window (P1-5) ---
        'all_bg_collision': float(wm_all_bg['collision']),
        'all_bg_offroad': float(wm_all_bg['offroad']),
        'all_bg_wrong_way': float(wm_all_bg['wrong_way']),
        'all_bg_kin_infeas': float(wm_all_bg['kinematic_infeasibility']),
        'ctrl_bg_obj_collision': float(wm_ctrl_bg_obj['collision']),
        'ctrl_bg_obj_offroad': float(wm_ctrl_bg_obj['offroad']),
        'ctrl_bg_obj_kin_infeas': float(wm_ctrl_bg_obj['kinematic_infeasibility']),
        **wm_ctrl_bg_win,
        **wm_leader_win,
        # --- Oracle Solvability Diagnostic & Corridor Integrity (P0-2, P0-3, P1-6) ---
        'oracle_outcome': oracle_res['outcome'],
        'oracle_solved': bool(oracle_res['solved']),
        'fail_step': oracle_res['fail_step'],
        'partner_id': oracle_res['partner_id'],
        'oracle_strict_feasible_rate': float(oracle_res['strict_feasible_rate']),
        'oracle_relax_rate': float(oracle_res['relax_rate']),
        'oracle_fallback_rate': float(oracle_res['fallback_rate']),
        'oracle_sdf_ooc_rate': float(np.mean(oracle_ooc)) if oracle_ooc else 0.0,
        'corridor_infeasible_rate': float(np.mean(corr_infeas_list)) if corr_infeas_list else 0.0,
        'corridor_fallback_max_viol': float(max(corr_fallback_viol_list)) if corr_fallback_viol_list else 0.0,
        'n_valid_corridors_mean': float(np.mean(n_valid_corr_list)) if n_valid_corr_list else 0.0,
        # --- Guidance & DT-CBF Diagnostics (P0-1, P2-2) ---
        'h_before': float(np.mean(h_before_list)) if h_before_list else 0.0,
        'h_after': float(np.mean(h_after_list)) if h_after_list else 0.0,
        'lin_resid_before': float(np.mean(lin_before_list)) if lin_before_list else 0.0,
        'lin_resid_after': float(np.mean(lin_after_list)) if lin_after_list else 0.0,
        'g_h_norm': float(np.mean(gnorm_list)) if gnorm_list else 0.0,
        'proj_active_rate': float(np.mean(proj_active_list)) if proj_active_list else 0.0,
        'proj_feasible_rate': float(np.mean(proj_feas_list)) if proj_feas_list else 1.0,
        'proj_infeasible_rate': float(np.mean(proj_infeas_list)) if proj_infeas_list else 0.0,
        'proj_infeasible_step_rate': float(np.mean(proj_infeas_step_list)) if proj_infeas_step_list else 0.0,
        'clip_active_rate': float(np.mean(clip_active_list)) if clip_active_list else 0.0,
        'guided_delta_m': float(np.mean(delta_m_list)) if delta_m_list else 0.0,
        'min_bg_clr_guide_m': float(min(min_bg_clr_list)) if min_bg_clr_list else 50.0,
        'max_bg_off_guide_m': float(max(max_bg_off_list)) if max_bg_off_list else 0.0,
        'guide_sdf_ooc_rate': float(np.mean(guide_sdf_ooc_list)) if guide_sdf_ooc_list else 0.0,
        # --- Latency & System Telemetry (P1-3, P2-4) ---
        'sample_ms_per_replan': float(np.mean(pure_sample_ms)) if pure_sample_ms else 0.0,
        'guidance_ms_per_replan': float(np.mean(g_arr)),
        'guidance_ms_p50': float(np.percentile(g_arr, 50)),
        'guidance_ms_p95': float(np.percentile(g_arr, 95)),
        'ego_plan_ms_per_step': float(np.mean(ego_plan_ms)) if ego_plan_ms else 0.0,
        'e2e_ms_per_step': float(total_e2e_ms / max(n_steps, 1)),
        'peak_vram_mib': peak_vram_mib,
        # --- Compact Realism Histograms (P1-9, Step 6 common-mask verified) ---
        'jsd_mask_mode': 'common_sim_log_valid',
        'sim_bg_hists': sim_ctrl_hists,
        'log_bg_hists': log_bg_hists,
    }
    return row


def resolve_shard_path(tfrecord_dir: Path, shard: str) -> Path:
    idx = shard.split('-')[-1]
    candidates = [
        tfrecord_dir / f'validation_tfexample.tfrecord-{idx}-of-00150',
        tfrecord_dir / f'{shard}.tfrecord',
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f'Cannot find TFRecord for shard={shard} under {tfrecord_dir}')


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str, str, str]]:
    done: set[tuple[str, str, str, str]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get('status') == 'OK':
                    done.add((
                        str(rec['scenario_id']),
                        str(rec['group_name']),
                        str(rec['ego_planner']),
                        str(rec.get('config_hash', '')),
                    ))
            except json.JSONDecodeError:
                continue
    return done


def main():
    ap = argparse.ArgumentParser(description='Step 5 multi-shard resumable formal evaluator')
    ap.add_argument('--tfrecord-dir', type=Path, default=Path('/mnt/d/womd_data/waymo_v1.2_tf/validation'))
    ap.add_argument('--id-json', type=Path, default=ROOT / 'docs/val_300_interactive_ids.json')
    ap.add_argument('--shards', default='all', help='Comma-separated shard names or "all"')
    ap.add_argument('--num-scenes', type=int, default=300, help='Cap total scenes from id-json (ordered by score)')
    ap.add_argument('--diagnostic', action='store_true', help='Use the 5 fixed diagnostic scenes from validation-00000')
    ap.add_argument('--suite', choices=('main7', 'alpha_sweep', 'ablation'), default='main7')
    ap.add_argument('--groups', default='', help='Optional comma-separated subset of group_name values to run')
    ap.add_argument('--ego-planners', default='oracle', help='Comma-separated ego planners: oracle, idm, or oracle,idm')
    ap.add_argument('--alpha', type=float, default=2.0, help='Pre-registered alpha for main7 / ablation')
    ap.add_argument('--alphas', default='0.5,2.0,5.0,10.0', help='Alphas for alpha_sweep')
    ap.add_argument('--eta', type=float, default=0.6)
    ap.add_argument('--inner-steps', type=int, default=3, help='Inner proximal gradient steps per guided ODE step')
    ap.add_argument('--w-bg-coll', type=float, default=2.5, help='Base weight for background-background collision avoidance')
    ap.add_argument('--w-bg-offroad', type=float, default=2.5, help='Base weight for background curb offroad avoidance')
    ap.add_argument('--bg-alpha-scale', type=float, default=0.5, help='Adaptive bg weight multiplier: max(1, bg_alpha_scale * alpha)')
    ap.add_argument('--d-safe', type=float, default=1.2, help='DT-CBF safety clearance threshold (meters)')
    ap.add_argument('--delta-max', type=float, default=0.8, help='Max normalized action step norm per inner iteration')
    ap.add_argument('--selector', choices=('corridor_attn', 'attention', 'ttc'), default='corridor_attn',
                    help='Leader selection rule (Step 5.6 default: corridor_attn)')
    ap.add_argument('--guide-start-k', type=int, default=2, help='First 0-indexed ODE/DDIM step for guidance (P1-2)')
    ap.add_argument('--passive-refresh-stride', type=int, default=1, help='Passive rollout refresh stride (1=every step, 0=frozen)')
    ap.add_argument('--replan', type=int, default=10)
    ap.add_argument('--oracle-candidates', type=int, default=120)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cfm-ckpt', default='/mnt/d/womd_data/runs/cfm_x1_smoke/CFM_x1_local_smoke_20261224214438/epoch=07.ckpt')
    ap.add_argument('--cfm-cfg', default=str(ROOT / 'configs/cfm_x1_local_smoke.yaml'))
    ap.add_argument('--vbd-ckpt', default='/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/epoch=09.ckpt')
    ap.add_argument('--vbd-cfg', default='/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/config.yaml')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'docs/step5_eval')
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / 'results.jsonl'
    meta_path = args.out_dir / 'run_meta.json'
    code_ver = get_code_version()

    alphas = [float(x) for x in args.alphas.split(',') if x.strip()]
    specs = build_group_specs(
        args.suite, args.alpha, alphas, args.guide_start_k, args.passive_refresh_stride, args.eta,
        inner_steps=args.inner_steps,
    )
    guide_hparams = {
        'inner_steps': args.inner_steps,
        'w_bg_coll': args.w_bg_coll,
        'w_bg_offroad': args.w_bg_offroad,
        'bg_alpha_scale': args.bg_alpha_scale,
        'd_safe': args.d_safe,
        'delta_max': args.delta_max,
        'selector': args.selector,
    }
    if args.groups.strip():
        want = {g.strip() for g in args.groups.split(',') if g.strip()}
        specs = [s for s in specs if s['group_name'] in want]
    if not specs:
        raise ValueError('No group specs selected!')

    ego_planners = [p.strip() for p in args.ego_planners.split(',') if p.strip()]
    for ep in ego_planners:
        if ep not in ('oracle', 'idm'):
            raise ValueError(f'Unknown ego planner: {ep}')

    # Build shard -> ordered scenario_ids map AND canonical full-file seed map (invariant to --shards / --num-scenes!)
    shard_to_ids: dict[str, list[str]] = {}
    canonical_seed_idx: dict[str, int] = {}
    if args.diagnostic:
        for i, sid in enumerate(DIAGNOSTIC_IDS):
            canonical_seed_idx[sid] = i
        shard_to_ids['validation-00000'] = list(DIAGNOSTIC_IDS[:args.num_scenes])
    else:
        id_data = json.loads(args.id_json.read_text(encoding='utf-8'))
        full_by_sh: dict[str, list[str]] = {}
        for item in id_data['selected']:
            full_by_sh.setdefault(str(item['shard']), []).append(str(item['scenario_id']))
        full_order = [sid for sh in sorted(full_by_sh) for sid in full_by_sh[sh]]
        canonical_seed_idx = {sid: i for i, sid in enumerate(full_order)}
        allowed_shards = None if args.shards == 'all' else {s.strip() for s in args.shards.split(',') if s.strip()}
        picked = []
        for item in id_data['selected']:
            sh = str(item['shard'])
            if allowed_shards is not None and sh not in allowed_shards:
                continue
            picked.append((sh, str(item['scenario_id'])))
            if len(picked) >= args.num_scenes:
                break
        for sh, sid in picked:
            shard_to_ids.setdefault(sh, []).append(sid)

    all_scene_order = [sid for sh in sorted(shard_to_ids) for sid in shard_to_ids[sh]]
    spec_hashes = {
        s['group_name']: compute_config_hash(
            s, guide_hparams, args.replan, args.oracle_candidates, args.seed,
            args.cfm_ckpt if s['backbone'].startswith('CFM') else args.vbd_ckpt,
        )
        for s in specs
    }
    completed = load_completed_keys(jsonl_path)
    total_jobs = len(all_scene_order) * len(specs) * len(ego_planners)
    matched_done = sum(
        1 for sid in all_scene_order for s in specs for ep in ego_planners
        if (sid, s['group_name'], ep, spec_hashes[s['group_name']]) in completed
    )
    print(
        f'[Step5] code={code_ver} suite={args.suite} shards={sorted(shard_to_ids)} '
        f'scenes={len(all_scene_order)} groups={len(specs)} ego_planners={ego_planners} '
        f'already_done={matched_done}/{total_jobs}',
        flush=True,
    )

    env = WaymaxEnvironment(
        dynamics_model=dynamics.StateDynamics(),
        config=EnvironmentConfig(
            controlled_object=ObjectType.VALID, max_num_objects=64, allow_new_objects_after_warmup=True
        ),
    )
    dataset = WaymaxTestDataset(
        data_dir=None, anchor_path=str(ROOT / 'VBD/vbd/data/cluster_64_center_dict.pkl'), max_object=N_SIM_AGENTS
    )

    need_cfm = any(s['backbone'].startswith('CFM') for s in specs)
    need_vbd = any(s['backbone'].startswith('VBD') for s in specs)
    cfm, vbd = None, None
    if need_cfm:
        cfm_cfg = yaml.safe_load(Path(args.cfm_cfg).read_text(encoding='utf-8'))
        cfm = CoSolvFlow(cfm_cfg).cuda().eval()
        cfm.load_state_dict(torch.load(args.cfm_ckpt, map_location='cpu', weights_only=False)['state_dict'], strict=True)
    if need_vbd:
        vbd_cfg = yaml.safe_load(Path(args.vbd_cfg).read_text(encoding='utf-8'))
        vbd = VBDTest(cfg=vbd_cfg, reward_func=None).cuda().eval()
        vbd.load_state_dict(torch.load(args.vbd_ckpt, map_location='cpu', weights_only=False)['state_dict'], strict=True)
        vbd.reset_agent_length(N_SIM_AGENTS)

    ego_idm_fn = None
    if 'idm' in ego_planners:
        def _active(st):
            return st.current_sim_trajectory.valid[..., 0]
        ego_idm_fn = jax.jit(
            agents.IDMRoutePolicy(is_controlled_func=lambda st: st.object_metadata.is_sdc & _active(st)).select_action
        )

    telemetry = {
        'code_version': code_ver,
        'suite': args.suite,
        'ego_planners': ego_planners,
        'groups': [s['group_name'] for s in specs],
        'config_hashes': spec_hashes,
        'guide_hparams': guide_hparams,
        'shards': {},
        'first_jit_ms': None,
        'retries': 0,
    }
    first_step_done = False

    with jsonl_path.open('a', encoding='utf-8') as fout:
        for shard in sorted(shard_to_ids):
            target_ids = shard_to_ids[shard]
            pending_in_shard = {
                sid for sid in target_ids
                if any((sid, s['group_name'], ep, spec_hashes[s['group_name']]) not in completed for s in specs for ep in ego_planners)
            }
            if not pending_in_shard:
                print(f'  [Shard {shard}] All {len(target_ids)} scenes already completed -> skipping.', flush=True)
                continue

            tfrecord_path = resolve_shard_path(args.tfrecord_dir, shard)
            t_sh0 = time.perf_counter()
            ds_cfg = DatasetConfig(
                path=str(tfrecord_path), max_num_objects=64, repeat=1, max_num_rg_points=30000, data_format=DataFormat.TFRECORD
            )
            n_run_shard = 0
            for sid, scenario in create_iter(ds_cfg):
                if sid not in pending_in_shard:
                    continue
                pending_in_shard.remove(sid)
                sc_idx = canonical_seed_idx[sid]
                sc_seed = int(args.seed) + sc_idx + 1

                t_jit0 = time.perf_counter()
                state0 = env.reset(scenario)
                sdf_cpu = RoadGraphSDF(state0, device='cpu')
                sdf_gpu = RoadGraphSDF(state0, device='cuda')
                frame = LocalFrenetFrame.from_state(state0, min_length=120.0)

                for ep in ego_planners:
                    for spec in specs:
                        cfg_h = spec_hashes[spec['group_name']]
                        key = (sid, spec['group_name'], ep, cfg_h)
                        if key in completed:
                            continue
                        for attempt in range(2):
                            try:
                                row = run_episode(
                                    env, scenario, sid, shard, dataset, sdf_cpu, sdf_gpu, frame,
                                    spec, ep, cfm, vbd, ego_idm_fn, args.replan, sc_seed,
                                    oracle_candidates=args.oracle_candidates, code_version=code_ver,
                                    guide_hparams=guide_hparams, config_hash=cfg_h,
                                )
                                if not first_step_done:
                                    telemetry['first_jit_ms'] = round((time.perf_counter() - t_jit0) * 1000.0, 1)
                                    first_step_done = True
                                fout.write(json.dumps(row, allow_nan=False) + '\n')
                                fout.flush()
                                os.fsync(fout.fileno())
                                completed.add(key)
                                n_run_shard += 1
                                print(
                                    f'  [{shard}|{sid}|{ep}|{spec["group_name"]}] '
                                    f'wm_coll={int(row["wm_ego_collision"])} wm_off={int(row["wm_ego_offroad"])} '
                                    f'win_bg={row["ctrl_bg_win_collision"]:.3f} all_bg={row["all_bg_collision"]:.3f} '
                                    f'ora={row["oracle_outcome"]} corr_inf={row["corridor_infeasible_rate"]:.2f} '
                                    f'gms={row["guidance_ms_per_replan"]:.1f} vram={row["peak_vram_mib"]:.0f}MiB',
                                    flush=True,
                                )
                                break
                            except torch.cuda.OutOfMemoryError:
                                telemetry['retries'] += 1
                                torch.cuda.empty_cache()
                                if attempt == 1:
                                    raise
                if not pending_in_shard:
                    break

            telemetry['shards'][shard] = {
                'tfrecord': str(tfrecord_path),
                'runs_executed': n_run_shard,
                'missing_ids': sorted(pending_in_shard),
                'elapsed_s': round(time.perf_counter() - t_sh0, 2),
            }
            if pending_in_shard:
                print(f'  [WARN Shard {shard}] Missing IDs: {sorted(pending_in_shard)}', flush=True)

    meta_path.write_text(json.dumps(telemetry, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'[Step5] DONE | total_completed={len(completed)}/{total_jobs} | jsonl={jsonl_path}', flush=True)


if __name__ == '__main__':
    main()
