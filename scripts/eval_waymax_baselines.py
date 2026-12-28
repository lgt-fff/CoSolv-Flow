#!/usr/bin/env python3
"""Unified Waymax closed-loop baseline evaluator for Step 2 (Log-Replay, IDM, VBD-Unguided, VBD-Guided)."""
from __future__ import annotations

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")

import jax
jax.config.update("jax_platform_name", "cpu")
from jax import numpy as jnp

import yaml
from PIL import Image

from waymax import agents, dynamics, datatypes
from waymax.utils import geometry
from waymax.datatypes.roadgraph import MapElementIds
from waymax.config import DatasetConfig, DataFormat, EnvironmentConfig, ObjectType
from waymax.metrics import LogDivergenceMetric, OverlapMetric
from waymax.metrics.comfort import KinematicsInfeasibilityMetric

from vbd.data.dataset import WaymaxTestDataset
from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.guidance_metrics import OverlapRewardSimple
from vbd.sim_agent.sim_actor import VBDTest, sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment
from vbd.sim_agent.waymax_metrics import (OffroadMetric, WrongWayMetric,
                                          compute_signed_distance_to_nearest_road_edge_point)
from vbd.waymax_visualization.plotting import plot_state

N_SIM_AGENTS = 32


DIAGNOSTIC_IDS = ('7814d53cb4bc728c', 'dca522a24f56a441', '37a552bf7e164c9f',
                  'fc5d15da167d235', 'd8a27963a2f09db5')
METHODS = ('Log-Replay', 'IDM', 'VBD-Unguided', 'VBD-Guided')


def current_valid(state):
    return np.asarray(state.current_sim_trajectory.valid).squeeze(-1)


def calculate_metrics(frames, valid, diagnostics=False):
    """Row zero is warm-up. Each object gets one vote over its valid future."""
    valid = np.stack(valid)
    results, events = {}, []
    for key in frames[0]:
        values = np.stack([np.asarray(m[key].value) for m in frames])
        mask = valid & np.stack([np.asarray(m[key].valid) for m in frames])
        if not np.isfinite(values[mask]).all():
            raise ValueError(f'Nonfinite valid {key}')
        name = 'collision' if key == 'overlap' else key
        scores = []
        for obj in np.flatnonzero(mask[1:].any(axis=0)):
            idx = np.flatnonzero(mask[:, obj])
            future = idx[idx > 0]
            hits = future[values[future, obj] > 0]
            if key in ('overlap', 'offroad'):
                # Ignore only the initial continuous episode. Count later recurrences.
                first = np.flatnonzero(valid[:, obj])[0]
                end = first
                while end < len(valid) and mask[end, obj] and values[end, obj] > 0:
                    end += 1
                hits = hits[hits >= end]
                score = bool(len(hits))
            elif key == 'wrong_way':
                score = len(hits) > 10
            else:
                score = values[future, obj].mean(dtype=np.float64)
            scores.append(score)
            if diagnostics and score and key != 'kinematic_infeasibility':
                events.append((name, int(obj), int(hits[0]), len(hits)))
        results[name] = float(np.mean(scores)) if scores else None
    results['n_objects'] = int(valid[1:].any(axis=0).sum())
    return results, events


@jax.jit
def compute_step_metrics(state):
    return {
        'overlap': OverlapMetric().compute(state),
        'offroad': OffroadMetric().compute(state),
        'wrong_way': WrongWayMetric().compute(state),
        'log_divergence': LogDivergenceMetric().compute(state),
        'kinematic_infeasibility': KinematicsInfeasibilityMetric().compute(state),
    }


@jax.jit
def run_log_replay(state):
    return datatypes.update_state_by_log(state, num_steps=1)


@jax.jit
def restore_background(state, controlled):
    """StateDynamics with ObjectType.VALID otherwise keeps departed log actors alive."""
    t = state.timestep
    def restore(sim, log):
        return sim.at[:, t].set(jnp.where(controlled, sim[:, t], log[:, t]))
    return state.replace(sim_trajectory=jax.tree_util.tree_map(restore, state.sim_trajectory, state.log_trajectory))


def diagnose_replay(state, start, events):
    log = state.log_trajectory
    for field in ('valid', 'x', 'y', 'yaw', 'vel_x', 'vel_y', 'length', 'width', 'z'):
        np.testing.assert_array_equal(np.asarray(getattr(state.sim_trajectory, field))[:, start:],
                                      np.asarray(getattr(log, field))[:, start:])
    print('  log parity OK | valid, pose, velocity and box dimensions')
    for name, obj, offset, count in events:
        t = start + offset
        detail = 'unexpected divergence: check metric'
        if name == 'collision':
            boxes = log.stack_fields(['x', 'y', 'length', 'width', 'yaw'])[:, t]
            pair = geometry.compute_pairwise_overlaps(boxes)[obj] & log.valid[:, t]
            partners = np.flatnonzero(pair).tolist()
            detail = f'logged bounding boxes intersect slots={partners}' if partners else 'unconfirmed overlap'
        elif name == 'offroad':
            corners = log.bbox_corners[obj, t]
            points = jnp.column_stack((corners, jnp.repeat(log.z[obj, t], 4)))
            signed = compute_signed_distance_to_nearest_road_edge_point(points, state.roadgraph_points)
            detail = f'logged corner vs mapped edge max_signed_m={float(signed.max()):.4f}'
        elif name == 'wrong_way':
            rg = state.roadgraph_points
            lanes = rg.valid & ((rg.types == MapElementIds.LANE_FREEWAY) | (rg.types == MapElementIds.LANE_SURFACE_STREET))
            nearby = lanes & (jnp.linalg.norm(rg.xy - log.xy[obj, t], axis=-1) < 3)
            diff = jnp.arctan2(rg.dir_y, rg.dir_x) - log.yaw[obj, t]
            angle = jnp.min(jnp.where(nearby, jnp.arccos(jnp.cos(diff)), jnp.inf))
            detail = f'logged heading vs nearby lanes min_deg={float(jnp.rad2deg(angle)):.2f}'
        print(f'  {name} slot={obj} id={int(state.object_metadata.ids[obj])} t={t} frames={count} {detail}')



def load_vbd_model(ckpt_path: Path, cfg_path: Path, device: str, guided: bool, args) -> VBDTest:
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if guided:
        model = VBDTest(
            cfg=cfg,
            reward_func=torch.nn.ModuleList([OverlapRewardSimple(clip=5.0, weight=args.guidance_weight)]),
            guidance_iter=args.guidance_iter,
            guidance_start=20,
            guidance_end=1,
            gradient_scale=args.gradient_scale,
            scale_grad_by_std=True,
            guide_mode="ctg",
        )
    else:
        model = VBDTest(cfg=cfg, reward_func=None)
    raw = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = raw["state_dict"] if "state_dict" in raw else raw
    model.load_state_dict(state_dict, strict=True)
    model.reset_agent_length(N_SIM_AGENTS)
    model.to(device)
    model.eval()
    return model


def prepare_scene(dataset, state):
    curr_valid = current_valid(state)
    sdc, = np.flatnonzero(state.object_metadata.is_sdc)
    if not curr_valid[sdc]:
        raise ValueError('SDC missing at replan')
    xy = np.asarray(state.current_sim_trajectory.xy)[:, 0]
    candidates = np.flatnonzero(curr_valid)
    distances = np.linalg.norm(xy[candidates] - xy[sdc], axis=-1)
    distances[candidates == sdc] = -1
    selected = np.sort(candidates[np.argsort(distances, kind='stable')[:N_SIM_AGENTS]])
    sample = dataset.process_scenario(state, int(state.timestep), use_log=False, selected_agents=selected)
    ids = np.asarray(sample['agents_id'], dtype=int)
    if not np.array_equal(np.sort(ids), selected):
        raise ValueError('Invalid mapping from VBD slots to Waymax objects')
    return dataset.__collate_fn__([sample]), ids


def sample_plan(model, batch):
    if model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    pred = model.sample_denoiser(batch, use_tqdm=False, save_history=False)
    if model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)
    elapsed = (time.perf_counter() - start) * 1000
    traj = pred['denoised_trajs'][0].detach().cpu().numpy()
    if not np.isfinite(traj).all():
        raise ValueError('Nonfinite trajectory')
    return traj, elapsed


def run_vbd(env, state, ids, plan, ego_idm):
    curr_valid = current_valid(state)
    sdc = np.asarray(state.object_metadata.is_sdc)
    keep = curr_valid[ids].copy()
    if ego_idm is not None:
        keep &= ~sdc[ids]
    active = ids[keep]
    # Compact the rows and IDs together. No padded ID reaches sample_to_action.
    action = sample_to_action(plan[:len(ids)][keep], np.ones(len(active), bool), active, len(curr_valid))
    outputs = [action]
    controlled = action.is_controlled
    if ego_idm is not None:
        ego = ego_idm({}, state, None, None)
        if not np.array_equal(ego.is_controlled, sdc & curr_valid) or not np.all(np.asarray(ego.action.valid)[sdc]):
            raise ValueError('Missing IDM action for SDC')
        outputs.append(ego)
        controlled = controlled | ego.is_controlled
    new_state = env.step_sim_agent(state, outputs)
    return restore_background(new_state, controlled), active


def evaluate(method, env, scenario, record_vis, dataset, model, idm, ego_idm, replan):
    t0 = time.perf_counter()
    state = env.reset(scenario)
    start = int(state.timestep)
    n_steps = int(state.remaining_timesteps)
    init_metrics = compute_step_metrics(state)
    frames, masks = [init_metrics], [current_valid(state)]
    states = [state] if record_vis else []
    sample_times, first_plan, high_ids = [], None, set()
    dual_steps = 0
    for t in range(n_steps):
        if method == 'Log-Replay':
            state = run_log_replay(state)
        elif method == 'IDM':
            out = idm({}, state, None, None)
            state = restore_background(env.jit_step(state, out.action), out.is_controlled)
        else:
            i = t % replan
            if i == 0:
                batch, ids = prepare_scene(dataset, state)
                plan, elapsed = sample_plan(model, batch)
                sample_times.append(elapsed)
            state, active = run_vbd(env, state, ids, plan[:, i], ego_idm)
            high_ids.update(active[active >= N_SIM_AGENTS].tolist())
            if ego_idm is not None and len(active):
                dual_steps += 1
            if t == 0:
                first_plan = (active, plan[:len(ids)][np.isin(ids, active), :, :2])
        if record_vis:
            states.append(state)
        masks.append(current_valid(state))
        frames.append(compute_step_metrics(state))
    is_log = method == 'Log-Replay'
    result, events = calculate_metrics(frames, masks, diagnostics=is_log)
    total = time.perf_counter() - t0
    if int(state.timestep) != start + n_steps or int(state.remaining_timesteps) != 0:
        raise RuntimeError('Incomplete rollout')
    if is_log:
        diagnose_replay(state, start, events)
    result.update(steps=n_steps, replans=len(sample_times), dual_steps=dual_steps,
                  vbd_slots_ge32=len(high_ids), guided_delta_m=None,
                  sample_ms_per_replan=float(np.mean(sample_times)) if sample_times else 0.0,
                  step_ms_e2e=1000 * total / n_steps, total_s=total)
    return result, states, first_plan



def save_visualizations(vis_dir: Path, scenario_id: str, states_by_method: dict):
    vis_dir.mkdir(parents=True, exist_ok=True)
    # 1. Side-by-side 2x2 snapshot grid at t=0, t=40, t=79
    order = ["Log-Replay", "IDM", "VBD-Unguided", "VBD-Guided"]
    for step_idx in (0, 40, 79):
        imgs = []
        for name in order:
            st_list = states_by_method[name]
            idx = min(step_idx, len(st_list) - 1)
            arr = plot_state(st_list[idx])
            imgs.append(Image.fromarray(arr))
        w, h = imgs[0].size
        grid = Image.new("RGB", (w * 2, h * 2))
        grid.paste(imgs[0], (0, 0))
        grid.paste(imgs[1], (w, 0))
        grid.paste(imgs[2], (0, h))
        grid.paste(imgs[3], (w, h))
        grid.save(vis_dir / f"{scenario_id}_grid_t{step_idx:02d}.png")

    # 2. Animated GIF (every 4th frame = 21 frames @ 5fps) comparing Log-Replay vs VBD-Unguided vs VBD-Guided
    gif_frames = []
    n_frames = min(len(states_by_method["Log-Replay"]), len(states_by_method["VBD-Unguided"]), len(states_by_method["VBD-Guided"]))
    for step_idx in range(0, n_frames, 4):
        im_log = Image.fromarray(plot_state(states_by_method["Log-Replay"][step_idx])).resize((400, 400))
        im_vbd = Image.fromarray(plot_state(states_by_method["VBD-Unguided"][step_idx])).resize((400, 400))
        im_gd = Image.fromarray(plot_state(states_by_method["VBD-Guided"][step_idx])).resize((400, 400))
        strip = Image.new("RGB", (1200, 400))
        strip.paste(im_log, (0, 0))
        strip.paste(im_vbd, (400, 0))
        strip.paste(im_gd, (800, 0))
        gif_frames.append(strip)
    if gif_frames:
        gif_frames[0].save(
            vis_dir / f"{scenario_id}_rollout_log_vbd_guided.gif",
            save_all=True,
            append_images=gif_frames[1:],
            duration=200,
            loop=0,
        )


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfrecord", type=str, default="/mnt/d/womd_data/waymo_v1.2_tf/validation/validation_tfexample.tfrecord-00000-of-00150")
    ap.add_argument("--id-json", type=Path, default=root / "code/docs/val_300_interactive_ids.json")
    ap.add_argument("--ckpt", type=Path, default=Path("/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/epoch=09.ckpt"))
    ap.add_argument("--cfg", type=Path, default=Path("/mnt/d/womd_data/runs/vbd_smoke/VBD_local_smoke_20261224184819/config.yaml"))
    ap.add_argument("--num-scenes", type=int, default=20)
    ap.add_argument("--num-vis", type=int, default=2)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-csv", type=Path)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--vis-dir", type=Path)
    ap.add_argument('--env-max-objects', type=int, default=64)
    ap.add_argument('--guidance-iter', type=int, default=2)
    ap.add_argument('--gradient-scale', type=float, default=0.05)
    ap.add_argument('--guidance-weight', type=float, default=-0.5)
    ap.add_argument('--control-mode', choices=('all', 'bg_only_ego_idm'), default='all')
    ap.add_argument('--diagnostic', action='store_true', help='Use five fixed scenes from the archived run')
    ap.add_argument('--scene-ids', nargs='+')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    args = ap.parse_args()
    # Keep partial or diagnostic runs separate from the archived Step 2 results.
    folder = root / 'code/docs/step2_5'
    tag = ('quick' if args.diagnostic else 'baseline') + f'_{args.control_mode}_{args.env_max_objects}'
    args.out_csv = args.out_csv or folder / f'{tag}.csv'
    args.out_json = args.out_json or folder / f'{tag}.json'
    args.vis_dir = args.vis_dir or folder / f'vis_{tag}'
    if args.diagnostic and args.scene_ids:
        ap.error('Use either --diagnostic or --scene-ids')
    if len(set(args.methods)) != len(args.methods):
        ap.error('Duplicate methods')
    if not (1 <= args.replan <= 80 and 1 <= args.env_max_objects <= 128 and args.guidance_iter > 0):
        ap.error('Check replan, env-max-objects and guidance-iter')
    set_seed(args.seed)
    id_data = json.loads(args.id_json.read_text(encoding='utf-8'))
    shard = [item['scenario_id'] for item in id_data['selected'] if item['shard'] == 'validation-00000']
    targets = DIAGNOSTIC_IDS if args.diagnostic else (args.scene_ids or shard[:args.num_scenes])
    remaining = set(targets)
    if not remaining or len(remaining) != len(targets) or args.num_scenes < 1:
        ap.error('Empty or duplicate scene IDs')
    print(f'Scenes={targets} mode={args.control_mode} max_objects={args.env_max_objects} '
          f'guidance={args.guidance_iter}/{args.gradient_scale}/{args.guidance_weight} save_history=False')
    cfg = EnvironmentConfig(controlled_object=ObjectType.VALID, max_num_objects=args.env_max_objects,
                            allow_new_objects_after_warmup=True)
    env = WaymaxEnvironment(dynamics_model=dynamics.StateDynamics(), config=cfg)
    def active(state):
        return state.current_sim_trajectory.valid[..., 0]
    idm = jax.jit(agents.IDMRoutePolicy(is_controlled_func=active).select_action)
    ego_idm = None
    if args.control_mode == 'bg_only_ego_idm':
        ego_idm = jax.jit(agents.IDMRoutePolicy(
            is_controlled_func=lambda st: st.object_metadata.is_sdc & active(st)).select_action)
    dataset = WaymaxTestDataset(data_dir=None, anchor_path=str(root / 'code/VBD/vbd/data/cluster_64_center_dict.pkl'),
                                max_object=N_SIM_AGENTS)
    models = {name: load_vbd_model(args.ckpt, args.cfg, args.device, name == 'VBD-Guided', args)
              for name in METHODS[2:] if name in args.methods}
    ds_cfg = DatasetConfig(path=args.tfrecord, max_num_objects=args.env_max_objects, repeat=1,
                           max_num_rg_points=30000, data_format=DataFormat.TFRECORD)
    rows = []
    for sid, scenario in create_iter(ds_cfg):
        if sid not in remaining:
            continue
        remaining.remove(sid)
        matched = len(targets) - len(remaining)
        print(f'[{matched}/{len(targets)}] scenario={sid}', flush=True)
        do_vis = matched <= args.num_vis and set(args.methods) == set(METHODS)
        visual, reference = {}, None
        for method in METHODS:
            if method not in args.methods:
                continue
            set_seed(args.seed + targets.index(sid) + 1)
            m, visual[method], plan = evaluate(method, env, scenario, do_vis, dataset, models.get(method),
                                               idm, ego_idm, args.replan)
            if method == 'VBD-Unguided':
                reference = plan
            if method == 'VBD-Guided' and reference is not None:
                # t=10 is the only replan with identical inputs in both closed loops.
                np.testing.assert_array_equal(plan[0], reference[0])
                if len(plan[0]):
                    m['guided_delta_m'] = float(np.linalg.norm(plan[1] - reference[1], axis=-1).mean())
            row = dict(scenario_id=sid, method=method, control_mode=args.control_mode, **m)
            rows.append(row)
            print(method, json.dumps(m, allow_nan=False), flush=True)
            if len(rows) == 1:
                args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.out_csv.open('w' if len(rows) == 1 else 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if len(rows) == 1:
                    writer.writeheader()
                writer.writerow(row)
        if do_vis:
            save_visualizations(args.vis_dir, sid, visual)
        if not remaining:
            break
    if remaining:
        raise RuntimeError(f'Missing scenarios: {sorted(remaining)}')
    summary = dict(num_scenes=len(targets), scene_ids=targets, config=vars(args), methods={})
    for method in args.methods:
        sub = [r for r in rows if r['method'] == method]
        stats = summary['methods'][method] = {}
        for key in ('collision', 'offroad', 'wrong_way', 'log_divergence', 'kinematic_infeasibility',
                    'sample_ms_per_replan', 'step_ms_e2e', 'guided_delta_m'):
            vals = [r[key] for r in sub if r[key] is not None]
            if vals:
                stats[key] = dict(mean=statistics.mean(vals), std=statistics.stdev(vals) if len(vals)>1 else 0., n=len(vals))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, default=str, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Completed {len(rows)} runs, saved {args.out_csv} and {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
