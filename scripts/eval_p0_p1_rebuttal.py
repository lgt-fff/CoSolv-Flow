#!/usr/bin/env python3
"""Targeted Top-100 Evaluator for P0 (Soft-Penalty beta_soft Sweep) & P1 (3-Seed Stability).

Runs strictly on the exact same machine/CUDA/PyTorch environment (self-contained single-variable tables),
using the exact frozen cloud-trained formal CFM-x1 checkpoint (`cfm_x1_formal/epoch=11.ckpt`),
the exact `val_top100_ids.json` split, and identical `preregistered_config.json` hyperparameters.
"""
from __future__ import annotations

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'VBD'), str(ROOT / 'scripts')]

import torch
import matplotlib
matplotlib.use('Agg')
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import jax
jax.config.update('jax_platform_name', 'cpu')
import yaml

from waymax import dynamics
from waymax.config import DataFormat, DatasetConfig, EnvironmentConfig, ObjectType

from vbd.data.dataset import WaymaxTestDataset
from vbd.data.waymax_utils import create_iter
from vbd.model.utils import set_seed
from vbd.sim_agent.sim_actor import sample_to_action
from vbd.sim_agent.waymax_env import WaymaxEnvironment

from cosolv.corridors import generate_corridors
from cosolv.flow_model import CoSolvFlow
from cosolv.geometry import LocalFrenetFrame, RoadGraphSDF, extract_sdc_state
from cosolv.guidance import CoSolvGuidance
from cosolv.mpc_oracle import FrenetMPCOracle, classify_oracle_episode
from eval_waymax_baselines import (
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
from eval_step5_formal import (
    calculate_window_bg_metrics,
    compute_kinematics_histograms,
    extract_log_replay_reference,
    load_completed_keys,
    resolve_shard_path,
)


def run_one_episode(
    env,
    scenario,
    scenario_id: str,
    shard: str,
    dataset,
    sdf_cpu: RoadGraphSDF,
    sdf_gpu: RoadGraphSDF,
    frame: LocalFrenetFrame,
    spec: dict[str, Any],
    cfm,
    sc_seed: int,
    config_hash: str,
    replan: int = 10,
    oracle_candidates: int = 120,
) -> dict[str, Any]:
    set_seed(sc_seed)
    state = env.reset(scenario)
    start_t = int(state.timestep)
    ego_idx, x_start, y_start, *_ = extract_sdc_state(state)
    s_start = float(frame.xy_to_frenet(np.array([x_start, y_start]))[0])
    n_steps = int(state.remaining_timesteps)
    n_obj = len(current_valid(state))

    log_ego_progress_m, log_sp, log_val = extract_log_replay_reference(scenario, frame, ego_idx, start_t, n_steps)
    target_prog = 0.0 if log_ego_progress_m < 1.0 else min(5.0, 0.3 * log_ego_progress_m)

    oracle = FrenetMPCOracle(frame=frame, sdf=sdf_cpu, num_candidates=oracle_candidates)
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

    mode = str(spec['mode'])
    alpha = float(spec['alpha'])
    beta_soft = float(spec['beta_soft'])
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

            guide = CoSolvGuidance(
                sdf=sdf_gpu,
                corridors=corr,
                ego_slot=ego_slot,
                mode=mode,
                alpha=alpha,
                k_ag=2,
                inner_steps=3,
                eta=0.6,
                rho=0.05,
                d_safe=1.2,
                beta_soft=beta_soft,
                delta_max=0.8,
                w_bg_coll=2.5,
                w_bg_offroad=2.5,
                bg_alpha_scale=0.5,
                selector='corridor_attn',
                passive_refresh_stride=1,
                scene_id=scenario_id,
                replan_id=replan_seq,
            )

            gen = torch.Generator(device=cfm.device)
            gen.manual_seed(int(sc_seed) * 1009 + replan_seq)
            x0 = torch.randn((1, N_SIM_AGENTS, 40, 2), generator=gen, device=cfm.device)

            pred = cfm.sample_ode(
                batch, ode_steps=8, solver='euler', x_0=x0,
                return_attn=True, guide_fn=guide, guide_start_k=2,
            )
            plan = pred['denoised_trajs'][0].detach().cpu().numpy()
            if guide.diagnostics:
                last_slots = guide.diagnostics[-1].get('leader_ids', [])
                active_leader_waymax_ids = [int(ids[s]) for s in last_slots if 0 <= int(s) < len(ids)]

        ego_out = oracle.plan(state)
        od = oracle.last_diagnostics
        strict_safe.append(od['strict_safe_count'])
        used_relax.append(od['used_relax'])
        used_fallback.append(od['used_fallback'])
        kin_viol.append(od['kin_violated'])
        oracle_ooc.append(bool(od.get('sdf_out_of_crop', False)))
        ego_plan_ms.append(float(od['oracle_step_ms']))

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
    all_bg_mask = np.ones(n_obj, dtype=bool)
    all_bg_mask[ego_idx] = False
    ego_only_mask = ~all_bg_mask
    wm_ego = calculate_group_metrics(frames, masks, ego_only_mask)
    wm_all_bg = calculate_group_metrics(frames, masks, all_bg_mask)
    wm_ctrl_bg_win = calculate_window_bg_metrics(frames, masks, ctrl_step_mask, ego_idx)
    wm_leader_raw = calculate_window_bg_metrics(frames, masks, leader_step_mask, ego_idx)
    common_jsd_mask = ctrl_step_mask[1:] & np.stack(masks[1:]) & log_val
    sim_ctrl_hists = compute_kinematics_histograms(speed_rec, common_jsd_mask, dt=0.1)
    log_bg_hists = compute_kinematics_histograms(log_sp, common_jsd_mask, dt=0.1)

    _, x_end, y_end, *_ = extract_sdc_state(state)
    s_end = float(frame.xy_to_frenet(np.array([x_end, y_end]))[0])
    progress_m = float(s_end - s_start)
    goal_reached = bool(progress_m >= target_prog)
    wm_safe = (not bool(any(ego_coll))) and (not bool(any(ego_off))) and (wm_ego['wrong_way'] == 0.0)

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

    return {
        'status': 'OK',
        'config_hash': config_hash,
        'shard': shard,
        'scenario_id': scenario_id,
        'seed': int(spec['base_seed']),
        'sc_seed': int(sc_seed),
        'group_name': spec['group_name'],
        'ego_planner': 'oracle',
        'backbone': 'CFM-x1-Euler-8',
        'mode': mode,
        'alpha': alpha,
        'beta_soft': beta_soft,
        'wm_ego_collision': bool(any(ego_coll)),
        'wm_ego_offroad': bool(any(ego_off)),
        'wm_ego_wrong_way': float(wm_ego['wrong_way']),
        'wm_ego_kin_infeas': float(wm_ego['kinematic_infeasibility']),
        'wm_ego_safe': bool(wm_safe),
        'wm_min_ego_clearance_m': float(min(clearances)) if clearances else 50.0,
        'wm_risk_hit': bool((min(clearances) < 2.0) if clearances else False),
        'ego_progress_m': progress_m,
        'target_progress_m': float(target_prog),
        'ego_goal_reached': goal_reached,
        'wm_episode_success': bool(wm_safe and goal_reached),
        'all_bg_collision': float(wm_all_bg['collision']),
        'all_bg_offroad': float(wm_all_bg['offroad']),
        **wm_ctrl_bg_win,
        'leader_win_collision': wm_leader_raw['ctrl_bg_win_collision'],
        'leader_win_offroad': wm_leader_raw['ctrl_bg_win_offroad'],
        'leader_win_kin_infeas': wm_leader_raw['ctrl_bg_win_kin_infeas'],
        'oracle_outcome': oracle_res['outcome'],
        'oracle_solved': bool(oracle_res['solved']),
        'e2e_ms_per_step': float(total_e2e_ms / max(n_steps, 1)),
        'sim_bg_hists': sim_ctrl_hists,
        'log_bg_hists': log_bg_hists,
    }


def main():
    ap = argparse.ArgumentParser(description='P0 beta_soft sweep + P1 3-seed Top-100 evaluator')
    ap.add_argument('--tfrecord-dir', type=Path, default=Path('./data/womd/tfrecord/validation'))
    ap.add_argument('--full-id-json', type=Path, default=ROOT / 'splits/val_300_interactive_ids.json')
    ap.add_argument('--top100-json', type=Path, default=ROOT / 'splits/val_300_interactive_ids.json')
    ap.add_argument('--cfm-ckpt', type=Path, default=ROOT / 'checkpoints/cfm_x1_formal.ckpt')
    ap.add_argument('--cfm-cfg', type=Path, default=ROOT / 'configs/cfm_x1_formal.yaml')
    ap.add_argument('--num-scenes', type=int, default=100)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / 'results.jsonl'

    # Canonical seed index matching eval_step5_formal.py exactly
    full_data = json.loads(args.full_id_json.read_text(encoding='utf-8'))
    full_by_sh: dict[str, list[str]] = {}
    for item in full_data['selected']:
        full_by_sh.setdefault(str(item['shard']), []).append(str(item['scenario_id']))
    full_order = [sid for sh in sorted(full_by_sh) for sid in full_by_sh[sh]]
    canonical_seed_idx = {sid: i for i, sid in enumerate(full_order)}

    top100 = json.loads(args.top100_json.read_text(encoding='utf-8'))['selected'][:args.num_scenes]
    shard_to_ids: dict[str, list[str]] = {}
    for item in top100:
        shard_to_ids.setdefault(str(item['shard']), []).append(str(item['scenario_id']))

    # Self-contained specs:
    # P0: beta_soft sweep {0.5, 1.0, 2.0 (default), 5.0, 10.0} at seed=42 + CoSolv-CBF ref at seed=42
    # P1: 3-seed stability {42, 43, 44} for CoSolv-CBF & Soft-Penalty(beta=2.0)
    specs = [
        {'group_name': 'soft_b0.5_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 0.5, 'base_seed': 42},
        {'group_name': 'soft_b1_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 1.0, 'base_seed': 42},
        {'group_name': 'soft_b2_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 42},
        {'group_name': 'soft_b5_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 5.0, 'base_seed': 42},
        {'group_name': 'soft_b10_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 10.0, 'base_seed': 42},
        {'group_name': 'soft_b20_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 20.0, 'base_seed': 42},
        {'group_name': 'soft_b50_s42', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 50.0, 'base_seed': 42},
        {'group_name': 'cosolv_s42', 'mode': 'cosolv_cbf', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 42},
        {'group_name': 'cosolv_s43', 'mode': 'cosolv_cbf', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 43},
        {'group_name': 'cosolv_s44', 'mode': 'cosolv_cbf', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 44},
        {'group_name': 'soft_b2_s43', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 43},
        {'group_name': 'soft_b2_s44', 'mode': 'soft_penalty', 'alpha': 5.0, 'beta_soft': 2.0, 'base_seed': 44},
    ]

    spec_hashes = {
        s['group_name']: hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:12]
        for s in specs
    }
    completed = load_completed_keys(jsonl_path)

    env = WaymaxEnvironment(
        dynamics_model=dynamics.StateDynamics(),
        config=EnvironmentConfig(
            controlled_object=ObjectType.VALID, max_num_objects=64, allow_new_objects_after_warmup=True
        ),
    )
    dataset = WaymaxTestDataset(
        data_dir=None, anchor_path=str(ROOT / 'VBD/vbd/data/cluster_64_center_dict.pkl'), max_object=N_SIM_AGENTS
    )
    cfm_cfg = yaml.safe_load(args.cfm_cfg.read_text(encoding='utf-8'))
    cfm = CoSolvFlow(cfm_cfg).cuda().eval()
    cfm.load_state_dict(torch.load(args.cfm_ckpt, map_location='cpu', weights_only=False)['state_dict'], strict=True)

    total_jobs = len(top100) * len(specs)
    done_cnt = 0
    t0 = time.perf_counter()

    with jsonl_path.open('a', encoding='utf-8') as fout:
        for shard in sorted(shard_to_ids):
            wanted = set(shard_to_ids[shard])
            tfrec = resolve_shard_path(args.tfrecord_dir, shard)
            ds_cfg = DatasetConfig(
                path=str(tfrec), max_num_objects=64, repeat=1, max_num_rg_points=30000, data_format=DataFormat.TFRECORD
            )
            found = 0
            for sid_raw, sc in create_iter(ds_cfg):
                sid = sid_raw.decode('utf-8') if isinstance(sid_raw, bytes) else str(sid_raw)
                if sid not in wanted:
                    continue
                found += 1
                need = [s for s in specs if (sid, s['group_name'], 'oracle', spec_hashes[s['group_name']]) not in completed]
                if not need:
                    done_cnt += len(specs)
                    if found >= len(wanted):
                        break
                    continue

                state0 = env.reset(sc)
                sdf_cpu = RoadGraphSDF(state0, device='cpu')
                sdf_gpu = RoadGraphSDF(state0, device='cuda')
                frame = LocalFrenetFrame.from_state(state0, min_length=120.0)
                sc_idx = canonical_seed_idx[sid]

                for s in need:
                    sc_seed = int(s['base_seed']) + sc_idx + 1
                    row = run_one_episode(
                        env, sc, sid, shard, dataset, sdf_cpu, sdf_gpu, frame,
                        s, cfm, sc_seed, spec_hashes[s['group_name']],
                    )
                    fout.write(json.dumps(row, allow_nan=False) + '\n')
                    fout.flush()
                    os.fsync(fout.fileno())
                    completed.add((sid, s['group_name'], 'oracle', spec_hashes[s['group_name']]))
                    done_cnt += 1
                if done_cnt % 20 == 0 or done_cnt == total_jobs:
                    el = time.perf_counter() - t0
                    print(f'[P0+P1] {done_cnt}/{total_jobs} done | elapsed={el:.1f}s ({el/max(done_cnt,1):.2f}s/ep)', flush=True)
                if found >= len(wanted):
                    break

    rows = [json.loads(l) for l in jsonl_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    print('\n=== P0 + P1 SUMMARY (Top-100, Local RTX 5060 Single-Variable) ===', flush=True)
    for s in specs:
        g = s['group_name']
        sub = [r for r in rows if r['group_name'] == g]
        n = len(sub)
        if not n:
            continue
        rs = np.mean([r['wm_risk_hit'] and r['oracle_solved'] for r in sub]) * 100
        solv = np.mean([r['oracle_solved'] for r in sub]) * 100
        coll = np.mean([r['wm_ego_collision'] for r in sub]) * 100
        unsolv = sum(r['oracle_outcome'] == 'FAIL_ORACLE_UNSOLVABLE' for r in sub)
        lbg = np.mean([r['leader_win_collision'] for r in sub]) * 100
        clr = np.mean([r['wm_min_ego_clearance_m'] for r in sub])
        print(f'  {g:16s} (N={n:3d}) | Risk&Solv={rs:5.1f}% | Solv={solv:5.1f}% | Coll={coll:5.1f}% | Unsolv={unsolv:2d} | Ldr-BG={lbg:5.1f}% | MinClr={clr:.3f}m', flush=True)


if __name__ == '__main__':
    main()
