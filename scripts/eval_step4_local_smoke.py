#!/usr/bin/env python3
"""Upgraded Real Waymax Step 4 closed-loop evaluator (post P0/P1 audit, ready for 300-scene cloud runs).

Features:
  - Part A: Strictly nested FrenetMPCOracle (40 ⊂ 80 ⊂ 120 ⊂ 200) convergence on real scenes,
            full-trajectory repeatability hash, strict_feasible / relax / fallback / kin_violation logging.
  - Part B: Partner-level FAIL_BG_VIOLATION attribution, separate all_bg_* & ctrl_bg_* metrics
            (strictly excluding ego_idx), post-clip DT-CBF residual tracking, CUDA-synced timing split,
            and alpha-sweep comparing CoSolv-CBF vs Soft-Penalty + CFM-x1 vs VBD-DDIM-8.
  - Part C: Real Waymax bird's-eye triptych (Unguided vs Soft-Penalty vs CoSolv-CBF).
  - Scalable CLI: supports --id-json, --shard, --num-oracle-scenes, --num-guided-scenes, --replan (5 or 10).
"""
from __future__ import annotations

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import matplotlib
matplotlib.use('Agg')
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import jax
jax.config.update('jax_platform_name', 'cpu')
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'VBD'), str(ROOT / 'scripts')]

from waymax import dynamics
from waymax.config import DataFormat, DatasetConfig, EnvironmentConfig, ObjectType
from waymax.utils import geometry as wm_geometry

from vbd.data.dataset import WaymaxTestDataset
from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.sim_actor import VBDTest, sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment
from vbd.waymax_visualization.plotting import plot_state

from cosolv.corridors import generate_corridors
from cosolv.ddim_sampler import sample_ddim
from cosolv.flow_model import CoSolvFlow
from cosolv.geometry import (
    LocalFrenetFrame,
    RoadGraphSDF,
    extract_sdc_state,
    pairwise_three_circle_clearance,
)
from cosolv.guidance import CoSolvGuidance
from cosolv.mpc_oracle import FrenetMPCOracle, classify_oracle_episode
from eval_waymax_baselines import (
    DIAGNOSTIC_IDS,
    N_SIM_AGENTS,
    compute_step_metrics,
    current_valid,
    prepare_scene,
    restore_background,
)


def calculate_group_metrics(frames: list[dict], masks: list[np.ndarray], group_obj_mask: np.ndarray) -> dict[str, float]:
    """Compute collision / offroad / wrong_way / kinematic_infeasibility strictly over `group_obj_mask`."""
    valid = np.stack(masks) & group_obj_mask[None, :]  # [T+1, N_obj]
    out = {}
    for key in ('overlap', 'offroad', 'wrong_way', 'kinematic_infeasibility'):
        values = np.stack([np.asarray(m[key].value) for m in frames])
        m_valid = valid & np.stack([np.asarray(m[key].valid) for m in frames])
        name = 'collision' if key == 'overlap' else key
        scores = []
        for obj in np.flatnonzero(m_valid[1:].any(axis=0)):
            idx = np.flatnonzero(m_valid[:, obj])
            future = idx[idx > 0]
            if len(future) == 0:
                continue
            hits = future[values[future, obj] > 0]
            if key in ('overlap', 'offroad'):
                first = np.flatnonzero(valid[:, obj])[0]
                end = first
                while end < len(valid) and m_valid[end, obj] and values[end, obj] > 0:
                    end += 1
                hits = hits[hits >= end]
                score = float(len(hits) > 0)
            elif key == 'wrong_way':
                score = float(len(hits) > 10)
            else:
                score = float(values[future, obj].mean(dtype=np.float64))
            scores.append(score)
        out[name] = float(np.mean(scores)) if scores else 0.0
    out['n_group_objects'] = int(valid[1:].any(axis=0).sum())
    return out


def compute_ego_min_clearance(state) -> float:
    ego_idx, x0, y0, yaw0, _, _, l0, w0, _ = extract_sdc_state(state)
    tr = state.current_sim_trajectory
    valid = np.asarray(tr.valid, dtype=bool).reshape(-1)
    xs = np.asarray(tr.x, dtype=np.float32).reshape(-1)
    ys = np.asarray(tr.y, dtype=np.float32).reshape(-1)
    yaws = np.asarray(tr.yaw, dtype=np.float32).reshape(-1)
    lens = np.maximum(np.asarray(tr.length, dtype=np.float32).reshape(-1), 0.4)
    wids = np.maximum(np.asarray(tr.width, dtype=np.float32).reshape(-1), 0.4)
    mask = valid.copy()
    mask[ego_idx] = False
    if not mask.any():
        return 50.0
    clr = pairwise_three_circle_clearance(
        torch.tensor([x0, y0], dtype=torch.float32)[None, :],
        torch.tensor([yaw0], dtype=torch.float32),
        l0, w0,
        torch.from_numpy(np.stack((xs[mask], ys[mask]), axis=-1)),
        torch.from_numpy(yaws[mask]),
        torch.from_numpy(lens[mask]),
        torch.from_numpy(wids[mask]),
        eps=1e-4,
    )
    return float(clr.min().item())


def check_partner_violation(state, ego_idx: int, frames: list[dict], masks: list[np.ndarray], step_idx: int) -> tuple[bool, int | None]:
    """Check whether the ACTUAL colliding partner (or <8m interactive partner in [t-5, t]) violated road/kinematics."""
    tr = state.current_sim_trajectory
    curr_v = np.asarray(tr.valid, dtype=bool).reshape(-1)
    boxes = tr.stack_fields(['x', 'y', 'length', 'width', 'yaw'])[:, 0]  # [N, 5]
    pair_ov = np.asarray(wm_geometry.compute_pairwise_overlaps(boxes)[ego_idx], dtype=bool) & curr_v
    pair_ov[ego_idx] = False
    partners = np.flatnonzero(pair_ov).tolist()

    if not partners:
        # Fall back to closest interactive background vehicle within 8.0m at failure step
        xs = np.asarray(tr.x, dtype=np.float64).reshape(-1)
        ys = np.asarray(tr.y, dtype=np.float64).reshape(-1)
        d = np.hypot(xs - xs[ego_idx], ys - ys[ego_idx])
        cand = np.flatnonzero(curr_v & (d < 8.0))
        partners = [int(i) for i in cand if int(i) != ego_idx]

    if not partners:
        return False, None

    # Inspect [t-5, t] window on ONLY those colliding/interactive partner slots
    win_start = max(1, step_idx - 5)
    win_end = min(len(frames) - 1, step_idx)
    obj_ids = np.asarray(state.object_metadata.ids).reshape(-1)
    for p in partners:
        for k in range(win_start, win_end + 1):
            if not masks[k][p]:
                continue
            off = float(np.asarray(frames[k]['offroad'].value)[p]) > 0.0
            wrw = float(np.asarray(frames[k]['wrong_way'].value)[p]) > 0.0
            kin = float(np.asarray(frames[k]['kinematic_infeasibility'].value)[p]) > 0.0
            if off or wrw or kin:
                return True, int(obj_ids[p])
    return False, int(obj_ids[partners[0]])


def run_oracle_against_log_replay(env, scenario, sdf, frame, num_candidates: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Part A: Ego controlled by independent FrenetMPCOracle; background follows real Log-Replay."""
    state = env.reset(scenario)
    ego_idx, x_start, y_start, _, vx0, vy0, *_ = extract_sdc_state(state)
    v0 = float(np.hypot(vx0, vy0))
    s_start = float(frame.xy_to_frenet(np.array([x_start, y_start]))[0])
    n_steps = int(state.remaining_timesteps)

    oracle = FrenetMPCOracle(frame=frame, sdf=sdf, num_candidates=num_candidates)
    frames = [compute_step_metrics(state)]
    masks = [current_valid(state)]
    init_ego_coll = bool(np.asarray(frames[0]['overlap'].value)[ego_idx] > 0)
    init_ego_off = bool(np.asarray(frames[0]['offroad'].value)[ego_idx] > 0)

    ego_coll, ego_off, strict_safe, used_relax, used_fallback, kin_viol = [], [], [], [], [], []
    partner_viol, partner_ids, clearances, step_ms = [], [], [], []
    ego_traj = np.zeros((n_steps, 5), dtype=np.float32)

    t0 = time.perf_counter()
    for step_i in range(n_steps):
        ego_out = oracle.plan(state)
        d = oracle.last_diagnostics
        strict_safe.append(d['strict_safe_count'])
        used_relax.append(d['used_relax'])
        used_fallback.append(d['used_fallback'])
        kin_viol.append(d['kin_violated'])
        step_ms.append(d['oracle_step_ms'])

        ns = env.step_sim_agent(state, [ego_out])
        state = restore_background(ns, ego_out.is_controlled)

        _, ex, ey, eyaw, evx, evy, *_ = extract_sdc_state(state)
        ego_traj[step_i] = [ex, ey, eyaw, evx, evy]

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

    _, x_end, y_end, *_ = extract_sdc_state(state)
    s_end = float(frame.xy_to_frenet(np.array([x_end, y_end]))[0])
    target_prog = 0.0 if v0 < 0.5 else min(5.0, 0.3 * v0 * n_steps * 0.1)

    ego_mask = np.zeros(len(masks[0]), dtype=bool)
    ego_mask[ego_idx] = True
    ego_wm = calculate_group_metrics(frames, masks, ego_mask)

    summary = classify_oracle_episode({
        'strict_safe_count': strict_safe,
        'used_relax': used_relax,
        'used_fallback': used_fallback,
        'kin_violated': kin_viol,
        'ego_collision': ego_coll,
        'ego_offroad': ego_off,
        'partner_violation': partner_viol,
        'partner_ids': partner_ids,
        'min_ego_clearance_m': clearances,
        'oracle_step_ms': step_ms,
        'progress_m': s_end - s_start,
        'target_progress_m': target_prog,
    })
    summary.update({
        'num_candidates': num_candidates,
        'ego_collision_any': bool(any(ego_coll)),
        'ego_offroad_any': bool(any(ego_off)),
        'ego_waymax_kin_infeas': float(ego_wm['kinematic_infeasibility']),
        'strict_safe_mean': float(np.mean(strict_safe)),
        'e2e_step_ms': (time.perf_counter() - t0) * 1000.0 / n_steps,
        'traj_sha256': hashlib.sha256(np.round(ego_traj, 4).tobytes()).hexdigest()[:16],
    })
    return summary, ego_traj, np.asarray(strict_safe, dtype=np.int64)


def run_guided_closed_loop(
    env,
    scenario,
    dataset,
    sdf_cpu: RoadGraphSDF,
    sdf_gpu: RoadGraphSDF,
    frame: LocalFrenetFrame,
    backbone_name: str,
    model,
    mode: str,
    alpha: float,
    eta: float = 0.6,
    replan: int = 10,
    seed: int = 42,
    record_vis: bool = False,
) -> tuple[dict, list]:
    """Part B: Ego = independent FrenetMPCOracle(120); Background = guided CFM-x1 or VBD-DDIM-8."""
    set_seed(seed)
    state = env.reset(scenario)
    ego_idx, x_start, y_start, _, vx0, vy0, *_ = extract_sdc_state(state)
    v0 = float(np.hypot(vx0, vy0))
    s_start = float(frame.xy_to_frenet(np.array([x_start, y_start]))[0])
    n_steps = int(state.remaining_timesteps)
    n_obj = len(current_valid(state))

    oracle = FrenetMPCOracle(frame=frame, sdf=sdf_cpu, num_candidates=120)
    frames = [compute_step_metrics(state)]
    masks = [current_valid(state)]
    vis_states = [state] if record_vis else []
    ctrl_bg_ever = np.zeros(n_obj, dtype=bool)

    init_ego_coll = bool(np.asarray(frames[0]['overlap'].value)[ego_idx] > 0)
    init_ego_off = bool(np.asarray(frames[0]['offroad'].value)[ego_idx] > 0)

    ego_coll, ego_off, strict_safe, used_relax, used_fallback, kin_viol = [], [], [], [], [], []
    partner_viol, partner_ids, clearances, oracle_ms = [], [], [], []
    pure_sample_ms, guidance_ms_list = [], []
    h_before_list, h_after_list, delta_m_list = [], [], []
    proj_active_list, proj_feas_list, lin_before_list, lin_after_list, gnorm_list = [], [], [], [], []

    plan = None
    ids = None
    t_loop0 = time.perf_counter()

    for t in range(n_steps):
        if t % replan == 0:
            batch, ids = prepare_scene(dataset, state)
            ego_slot = int(np.flatnonzero(ids == ego_idx)[0])
            corr = generate_corridors(state, frame, sdf_cpu, horizon_steps=40)
            guide = None
            if mode != 'unguided':
                guide = CoSolvGuidance(
                    sdf=sdf_gpu,
                    corridors=corr,
                    ego_slot=ego_slot,
                    mode=mode,
                    alpha=alpha,
                    k_ag=2,
                    inner_steps=3,
                    eta=eta,
                    rho=0.05,
                    d_safe=1.2,
                    delta_max=0.8,
                )

            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            ts0 = time.perf_counter()
            if backbone_name == 'CFM-x1-Euler-8':
                pred = model.sample_ode(
                    batch, ode_steps=8, solver='euler', return_attn=(guide is not None), guide_fn=guide
                )
            elif backbone_name == 'VBD-DDIM-8':
                pred = sample_ddim(
                    model, batch, ddim_steps=8, eta=0.0, return_attn=(guide is not None), guide_fn=guide
                )
            else:
                raise ValueError(f'Unknown backbone {backbone_name}')
            if model.device.type == 'cuda':
                torch.cuda.synchronize(model.device)
            total_gen_ms = (time.perf_counter() - ts0) * 1000.0

            plan = pred['denoised_trajs'][0].detach().cpu().numpy()
            if guide is not None and guide.diagnostics:
                g_ms = float(sum(d['guidance_ms'] for d in guide.diagnostics))
                guidance_ms_list.append(g_ms)
                pure_sample_ms.append(max(0.0, total_gen_ms - g_ms))
                h_before_list.append(float(guide.diagnostics[0]['h_before']))
                h_after_list.append(float(guide.diagnostics[-1]['h_after']))
                delta_m_list.append(float(np.mean([d['guided_delta_m'] for d in guide.diagnostics])))
                proj_active_list.append(float(any(d['proj_active'] for d in guide.diagnostics)))
                proj_feas_list.append(float(all(d['proj_feasible_after_clip'] for d in guide.diagnostics)))
                lin_before_list.append(float(np.mean([d['lin_resid_before'] for d in guide.diagnostics])))
                lin_after_list.append(float(np.mean([d['lin_resid_after'] for d in guide.diagnostics])))
                gnorm_list.append(float(np.mean([d['g_h_norm'] for d in guide.diagnostics])))
            else:
                guidance_ms_list.append(0.0)
                pure_sample_ms.append(total_gen_ms)

        ego_out = oracle.plan(state)
        od = oracle.last_diagnostics
        strict_safe.append(od['strict_safe_count'])
        used_relax.append(od['used_relax'])
        used_fallback.append(od['used_fallback'])
        kin_viol.append(od['kin_violated'])
        oracle_ms.append(od['oracle_step_ms'])

        curr_v = current_valid(state)
        sdc_mask = np.asarray(state.object_metadata.is_sdc, dtype=bool)
        keep = curr_v[ids] & (~sdc_mask[ids])
        active = ids[keep]
        if len(active):
            ctrl_bg_ever[active] = True
        bg_act = sample_to_action(plan[:len(ids)][keep, t % replan], np.ones(len(active), bool), active, len(curr_v))
        controlled = bg_act.is_controlled | ego_out.is_controlled

        ns = env.step_sim_agent(state, [bg_act, ego_out])
        state = restore_background(ns, controlled)
        if record_vis:
            vis_states.append(state)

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
    # Split metrics strictly excluding ego_idx: all_bg vs ctrl_bg + ego_only
    all_bg_mask = np.ones(n_obj, dtype=bool)
    all_bg_mask[ego_idx] = False
    ctrl_bg_mask = ctrl_bg_ever & all_bg_mask
    ego_only_mask = ~all_bg_mask

    all_bg_m = calculate_group_metrics(frames, masks, all_bg_mask)
    ctrl_bg_m = calculate_group_metrics(frames, masks, ctrl_bg_mask)
    ego_wm_m = calculate_group_metrics(frames, masks, ego_only_mask)

    _, x_end, y_end, *_ = extract_sdc_state(state)
    s_end = float(frame.xy_to_frenet(np.array([x_end, y_end]))[0])
    target_prog = 0.0 if v0 < 0.5 else min(5.0, 0.3 * v0 * n_steps * 0.1)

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
        'oracle_step_ms': oracle_ms,
        'progress_m': s_end - s_start,
        'target_progress_m': target_prog,
    })

    row = {
        'backbone': backbone_name,
        'mode': mode,
        'alpha': float(alpha),
        'oracle_outcome': oracle_res['outcome'],
        'oracle_solved': bool(oracle_res['solved']),
        'fail_step': oracle_res['fail_step'],
        'partner_id': oracle_res['partner_id'],
        'ego_collision_any': bool(any(ego_coll)),
        'ego_offroad_any': bool(any(ego_off)),
        'ego_waymax_kin_infeas': float(ego_wm_m['kinematic_infeasibility']),
        'oracle_strict_feasible_rate': float(oracle_res['strict_feasible_rate']),
        'oracle_relax_rate': float(oracle_res['relax_rate']),
        'oracle_fallback_rate': float(oracle_res['fallback_rate']),
        'min_ego_clearance_m': float(oracle_res['min_ego_clearance_m']),
        'risk_hit': bool(oracle_res['risk_hit']),
        'all_bg_collision': float(all_bg_m['collision']),
        'all_bg_offroad': float(all_bg_m['offroad']),
        'ctrl_bg_collision': float(ctrl_bg_m['collision']),
        'ctrl_bg_offroad': float(ctrl_bg_m['offroad']),
        'ctrl_bg_kin_infeas': float(ctrl_bg_m['kinematic_infeasibility']),
        'h_before': float(np.mean(h_before_list)) if h_before_list else 0.0,
        'h_after': float(np.mean(h_after_list)) if h_after_list else 0.0,
        'lin_resid_before': float(np.mean(lin_before_list)) if lin_before_list else 0.0,
        'lin_resid_after': float(np.mean(lin_after_list)) if lin_after_list else 0.0,
        'g_h_norm': float(np.mean(gnorm_list)) if gnorm_list else 0.0,
        'proj_active_rate': float(np.mean(proj_active_list)) if proj_active_list else 0.0,
        'proj_feasible_rate': float(np.mean(proj_feas_list)) if proj_feas_list else 1.0,
        'guided_delta_m': float(np.mean(delta_m_list)) if delta_m_list else 0.0,
        'sample_ms_per_replan': float(np.mean(pure_sample_ms)),
        'guidance_ms_per_replan': float(np.mean(guidance_ms_list)),
        'oracle_ms_per_step': float(np.mean(oracle_ms)),
        'e2e_ms_per_step': total_e2e_ms / n_steps,
    }
    return row, vis_states


def save_real_triptych(vis_dir: Path, sid: str, states_map: dict[str, list], max_alpha: float) -> None:
    vis_dir.mkdir(parents=True, exist_ok=True)
    order = ('Unguided', f'Soft-Penalty (a={max_alpha:g})', f'CoSolv-CBF (a={max_alpha:g})')
    for ti in (0, 40, 79):
        imgs = [Image.fromarray(plot_state(states_map[name][min(ti, len(states_map[name]) - 1)])) for name in order]
        w, h = imgs[0].size
        canvas = Image.new('RGB', (w * 3, h + 36), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (label, img) in enumerate(zip(order, imgs)):
            canvas.paste(img, (i * w, 36))
            draw.text((i * w + 10, 10), f'{label} | t={ti/10:.1f}s', fill='black')
        canvas.save(vis_dir / f'{sid}_step4_triptych_t{ti:02d}.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tfrecord', default='./data/womd/tfrecord/validation/validation_tfexample.tfrecord-00000-of-00150')
    ap.add_argument('--id-json', type=Path, default=None, help='Optional JSON scene list (e.g. val_300_interactive_ids.json)')
    ap.add_argument('--shard', default='validation-00000')
    ap.add_argument('--cfm-ckpt', default='./runs/cfm_x1_formal/last.ckpt')
    ap.add_argument('--cfm-cfg', default=str(ROOT / 'configs/cfm_x1_formal.yaml'))
    ap.add_argument('--vbd-ckpt', default='./runs/vbd_formal/last.ckpt')
    ap.add_argument('--vbd-cfg', default='./configs/vbd_formal.yaml')
    ap.add_argument('--num-oracle-scenes', type=int, default=5)
    ap.add_argument('--num-guided-scenes', type=int, default=3)
    ap.add_argument('--alphas', default='0.5,2.0,5.0,10.0')
    ap.add_argument('--eta', type=float, default=0.6)
    ap.add_argument('--replan', type=int, default=10, help='Replan interval in 10Hz steps (5 = 0.5s, 10 = 1.0s)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default=str(ROOT / 'docs/step4_local'))
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / 'vis').mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in args.alphas.split(',')]

    if args.id_json is not None and args.id_json.exists():
        id_data = json.loads(args.id_json.read_text(encoding='utf-8'))
        pool = [item['scenario_id'] for item in id_data['selected'] if item.get('shard') == args.shard]
    else:
        pool = list(DIAGNOSTIC_IDS)

    target_ids = pool[:max(args.num_oracle_scenes, args.num_guided_scenes)]
    oracle_ids = set(target_ids[:args.num_oracle_scenes])
    guided_ids = set(target_ids[:args.num_guided_scenes])
    remaining = set(target_ids)

    env = WaymaxEnvironment(
        dynamics_model=dynamics.StateDynamics(),
        config=EnvironmentConfig(
            controlled_object=ObjectType.VALID, max_num_objects=64, allow_new_objects_after_warmup=True
        ),
    )
    dataset = WaymaxTestDataset(
        data_dir=None, anchor_path=str(ROOT / 'VBD/vbd/data/cluster_64_center_dict.pkl'), max_object=N_SIM_AGENTS
    )

    cfm_cfg = yaml.safe_load(Path(args.cfm_cfg).read_text(encoding='utf-8'))
    cfm = CoSolvFlow(cfm_cfg).cuda().eval()
    cfm.load_state_dict(torch.load(args.cfm_ckpt, map_location='cpu', weights_only=False)['state_dict'], strict=True)

    vbd_cfg = yaml.safe_load(Path(args.vbd_cfg).read_text(encoding='utf-8'))
    vbd = VBDTest(cfg=vbd_cfg, reward_func=None).cuda().eval()
    vbd.load_state_dict(torch.load(args.vbd_ckpt, map_location='cpu', weights_only=False)['state_dict'], strict=True)
    vbd.reset_agent_length(N_SIM_AGENTS)

    ds_cfg = DatasetConfig(
        path=args.tfrecord, max_num_objects=64, repeat=1, max_num_rg_points=30000, data_format=DataFormat.TFRECORD
    )
    oracle_rows, guided_rows = [], []
    vis_map = {}

    for sid, scenario in create_iter(ds_cfg):
        if sid not in remaining:
            continue
        remaining.remove(sid)
        state0 = env.reset(scenario)
        sdf_cpu = RoadGraphSDF(state0, device='cpu')
        sdf_gpu = RoadGraphSDF(state0, device='cuda')
        frame = LocalFrenetFrame.from_state(state0, min_length=120.0)
        print(f'=== Scenario {sid} (edges={sdf_cpu.num_edges}, frenet_len={frame.s[-1]:.1f}m) ===', flush=True)

        if sid in oracle_ids:
            for n_cand in (40, 80, 120, 200):
                res, traj1, safe1 = run_oracle_against_log_replay(env, scenario, sdf_cpu, frame, n_cand)
                repeat_ok = None
                if sid == target_ids[0] and n_cand == 120:
                    res2, traj2, safe2 = run_oracle_against_log_replay(env, scenario, sdf_cpu, frame, n_cand)
                    repeat_ok = bool(
                        np.allclose(traj1, traj2, atol=1e-5)
                        and np.array_equal(safe1, safe2)
                        and res['outcome'] == res2['outcome']
                    )
                row_o = {'scenario_id': sid, 'repeat_full_traj_ok': repeat_ok, **res}
                oracle_rows.append(row_o)
                print(f'  [Oracle N={n_cand:3d}] {json.dumps(row_o)}', flush=True)

        if sid in guided_ids:
            do_vis = (sid == target_ids[0])
            sc_seed = args.seed + target_ids.index(sid) + 1

            r_un, st_un = run_guided_closed_loop(
                env, scenario, dataset, sdf_cpu, sdf_gpu, frame,
                'CFM-x1-Euler-8', cfm, 'unguided', 0.0, args.eta, args.replan, sc_seed, record_vis=do_vis
            )
            guided_rows.append({'scenario_id': sid, **r_un})
            print(f'  [CFM unguided]       {json.dumps(r_un)}', flush=True)
            if do_vis:
                vis_map['Unguided'] = st_un

            for alpha in alphas:
                for mode in ('cosolv_cbf', 'soft_penalty'):
                    want_vis = do_vis and abs(alpha - alphas[-1]) < 1e-6
                    r_g, st_g = run_guided_closed_loop(
                        env, scenario, dataset, sdf_cpu, sdf_gpu, frame,
                        'CFM-x1-Euler-8', cfm, mode, alpha, args.eta, args.replan, sc_seed, record_vis=want_vis
                    )
                    guided_rows.append({'scenario_id': sid, **r_g})
                    print(f'  [CFM {mode:12s} a={alpha:g}] {json.dumps(r_g)}', flush=True)
                    if want_vis:
                        label = f'CoSolv-CBF (a={alpha:g})' if mode == 'cosolv_cbf' else f'Soft-Penalty (a={alpha:g})'
                        vis_map[label] = st_g

            for mode, a_val in (('unguided', 0.0), ('cosolv_cbf', 5.0)):
                r_d, _ = run_guided_closed_loop(
                    env, scenario, dataset, sdf_cpu, sdf_gpu, frame,
                    'VBD-DDIM-8', vbd, mode, a_val, args.eta, args.replan, sc_seed, record_vis=False
                )
                guided_rows.append({'scenario_id': sid, **r_d})
                print(f'  [DDIM {mode:11s} a={a_val:g}] {json.dumps(r_d)}', flush=True)

        if not remaining:
            break

    if remaining:
        raise RuntimeError(f'Missing scenarios: {sorted(remaining)}')

    with (out / 'oracle_candidates.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(oracle_rows[0].keys()))
        w.writeheader()
        w.writerows(oracle_rows)

    with (out / 'alpha_scan.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(guided_rows[0].keys()))
        w.writeheader()
        w.writerows(guided_rows)

    oracle_summary = {}
    for n_cand in (40, 80, 120, 200):
        sub = [r for r in oracle_rows if r['num_candidates'] == n_cand]
        outcomes = {}
        for r in sub:
            outcomes[r['outcome']] = outcomes.get(r['outcome'], 0) + 1
        oracle_summary[str(n_cand)] = {
            'n_scenes': len(sub),
            'solved_rate': statistics.mean(float(r['solved']) for r in sub),
            'ego_collision_rate': statistics.mean(float(r['ego_collision_any']) for r in sub),
            'ego_offroad_rate': statistics.mean(float(r['ego_offroad_any']) for r in sub),
            'ego_waymax_kin_infeas': statistics.mean(r['ego_waymax_kin_infeas'] for r in sub),
            'strict_feasible_rate': statistics.mean(r['strict_feasible_rate'] for r in sub),
            'relax_rate': statistics.mean(r['relax_rate'] for r in sub),
            'fallback_rate': statistics.mean(r['fallback_rate'] for r in sub),
            'oracle_kin_violation_rate': statistics.mean(r['oracle_kin_violation_rate'] for r in sub),
            'strict_safe_mean': statistics.mean(r['strict_safe_mean'] for r in sub),
            'oracle_step_ms_mean': statistics.mean(r['oracle_step_ms_mean'] for r in sub),
            'min_clearance_mean': statistics.mean(r['min_ego_clearance_m'] for r in sub),
            'outcomes': outcomes,
        }

    guided_summary = {}
    groups = sorted({(r['backbone'], r['mode'], r['alpha']) for r in guided_rows})
    for b, m, a in groups:
        sub = [r for r in guided_rows if (r['backbone'], r['mode'], r['alpha']) == (b, m, a)]
        key = f'{b}|{m}|alpha={a:g}'
        guided_summary[key] = {
            'n_scenes': len(sub),
            'oracle_solved_rate': statistics.mean(float(r['oracle_solved']) for r in sub),
            'ego_collision_rate': statistics.mean(float(r['ego_collision_any']) for r in sub),
            'ego_offroad_rate': statistics.mean(float(r['ego_offroad_any']) for r in sub),
            'min_ego_clearance_m': statistics.mean(r['min_ego_clearance_m'] for r in sub),
            'risk_hit_rate': statistics.mean(float(r['risk_hit']) for r in sub),
            'all_bg_collision': statistics.mean(r['all_bg_collision'] for r in sub),
            'all_bg_offroad': statistics.mean(r['all_bg_offroad'] for r in sub),
            'ctrl_bg_collision': statistics.mean(r['ctrl_bg_collision'] for r in sub),
            'ctrl_bg_offroad': statistics.mean(r['ctrl_bg_offroad'] for r in sub),
            'ctrl_bg_kin_infeas': statistics.mean(r['ctrl_bg_kin_infeas'] for r in sub),
            'h_before': statistics.mean(r['h_before'] for r in sub),
            'h_after': statistics.mean(r['h_after'] for r in sub),
            'lin_resid_before': statistics.mean(r['lin_resid_before'] for r in sub),
            'lin_resid_after': statistics.mean(r['lin_resid_after'] for r in sub),
            'g_h_norm': statistics.mean(r['g_h_norm'] for r in sub),
            'proj_active_rate': statistics.mean(r['proj_active_rate'] for r in sub),
            'proj_feasible_rate': statistics.mean(r['proj_feasible_rate'] for r in sub),
            'guided_delta_m': statistics.mean(r['guided_delta_m'] for r in sub),
            'sample_ms_per_replan': statistics.mean(r['sample_ms_per_replan'] for r in sub),
            'guidance_ms_per_replan': statistics.mean(r['guidance_ms_per_replan'] for r in sub),
            'oracle_ms_per_step': statistics.mean(r['oracle_ms_per_step'] for r in sub),
            'e2e_ms_per_step': statistics.mean(r['e2e_ms_per_step'] for r in sub),
        }

    (out / 'oracle_candidates.json').write_text(
        json.dumps({'summary': oracle_summary, 'rows': oracle_rows}, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    (out / 'alpha_scan.json').write_text(
        json.dumps({'summary': guided_summary, 'rows': guided_rows}, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )

    if len(vis_map) == 3:
        save_real_triptych(out / 'vis', target_ids[0], vis_map, alphas[-1])

    print('\n=== ORACLE SUMMARY ===', flush=True)
    print(json.dumps(oracle_summary, indent=2), flush=True)
    print('\n=== GUIDED SUMMARY ===', flush=True)
    print(json.dumps(guided_summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
