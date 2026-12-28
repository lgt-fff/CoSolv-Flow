#!/usr/bin/env python3
"""Step 5 Statistical Aggregation: Paired Bootstrap 95% CI, Paired Significance Tests, Stratification & JSD.

Reads per-scene `results.jsonl` written by `eval_step5_formal.py` and outputs:
  - `summary_stats.json`: group means + 95% paired Bootstrap CI (B=2000), paired differences + p-values +
    Cohen's d_z, high-conflict subset (top-33% interaction score) stratification, and exact JSD realism
    (speed / accel / jerk vs Log-Replay).
  - `summary_table.md`: publication-ready Markdown summary tables.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


KEY_METRICS = (
    'wm_ego_collision',
    'wm_ego_offroad',
    'wm_ego_wrong_way',
    'wm_ego_kin_infeas',
    'wm_ego_safe',
    'wm_episode_success',
    'wm_min_ego_clearance_m',
    'wm_risk_hit',
    'wm_risk_hit_and_solved',
    'ego_progress_m',
    'all_bg_collision',
    'all_bg_offroad',
    'ctrl_bg_obj_collision',
    'ctrl_bg_win_collision',
    'ctrl_bg_win_offroad',
    'ctrl_bg_win_kin_infeas',
    'ctrl_bg_delta_collision',
    'ctrl_bg_exposure_steps_mean',
    'leader_win_collision',
    'leader_win_offroad',
    'leader_win_kin_infeas',
    'leader_exposure_steps_mean',
    'oracle_solved',
    'oracle_strict_feasible_rate',
    'oracle_relax_rate',
    'oracle_fallback_rate',
    'corridor_infeasible_rate',
    'proj_active_rate',
    'proj_feasible_rate',
    'proj_infeasible_rate',
    'proj_infeasible_step_rate',
    'guided_delta_m',
    'sample_ms_per_replan',
    'guidance_ms_per_replan',
    'guidance_ms_p50',
    'guidance_ms_p95',
    'e2e_ms_per_step',
    'peak_vram_mib',
)


def jensen_shannon_divergence(p_counts: np.ndarray, q_counts: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p_counts, dtype=np.float64)
    q = np.asarray(q_counts, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 20261225) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n else 0.0
    if n <= 1:
        return {'mean': mean, 'ci_low': mean, 'ci_high': mean, 'std': 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'mean': mean, 'ci_low': float(lo), 'ci_high': float(hi), 'std': float(np.std(arr, ddof=1))}


BINARY_METRICS = {
    'wm_ego_collision',
    'wm_ego_offroad',
    'wm_ego_safe',
    'wm_episode_success',
    'oracle_solved',
    'wm_risk_hit',
    'wm_risk_hit_and_solved',
}


def common_safe_clearance_comparison(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Paired min ego clearance strictly on jointly collision-free scenes (avoids survivorship bias)."""
    common_safe = sorted(
        s for s in (set(rows_a.keys()) & set(rows_b.keys()))
        if (not bool(rows_a[s].get('wm_ego_collision', False)))
        and (not bool(rows_b[s].get('wm_ego_collision', False)))
    )
    if not common_safe:
        return {'n_paired': 0}
    va = np.array([float(rows_a[s]['wm_min_ego_clearance_m']) for s in common_safe], dtype=np.float64)
    vb = np.array([float(rows_b[s]['wm_min_ego_clearance_m']) for s in common_safe], dtype=np.float64)
    diff = va - vb
    ci = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    p_val = 1.0
    if len(diff) >= 2 and np.any(np.abs(diff) > 1e-12):
        try:
            _, p_w = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
            p_val = float(p_w)
        except ValueError:
            p_val = 1.0
    return {
        'n_paired': len(common_safe),
        'mean_a': float(va.mean()),
        'mean_b': float(vb.mean()),
        'diff_a_minus_b': ci['mean'],
        'ci_low': ci['ci_low'],
        'ci_high': ci['ci_high'],
        'cohen_dz': float(ci['mean'] / sd) if sd > 1e-12 else 0.0,
        'test_type': 'wilcoxon_common_safe',
        'p_value': p_val,
    }


def paired_comparison(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    metric: str,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    common = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    if not common:
        return {'n_paired': 0}
    va = np.array([float(rows_a[s][metric]) for s in common], dtype=np.float64)
    vb = np.array([float(rows_b[s][metric]) for s in common], dtype=np.float64)
    diff = va - vb
    ci = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohen_dz = float(ci['mean'] / sd) if sd > 1e-12 else 0.0

    out = {
        'n_paired': len(common),
        'mean_a': float(va.mean()),
        'mean_b': float(vb.mean()),
        'diff_a_minus_b': ci['mean'],
        'ci_low': ci['ci_low'],
        'ci_high': ci['ci_high'],
        'cohen_dz': cohen_dz,
    }
    if metric in BINARY_METRICS:
        # Exact two-sided McNemar test on discordant binary pairs (n01: A=0,B=1; n10: A=1,B=0)
        ba = va > 0.5
        bb = vb > 0.5
        n01 = int(((~ba) & bb).sum())
        n10 = int((ba & (~bb)).sum())
        n_disc = n01 + n10
        p_mc = float(stats.binomtest(min(n01, n10), n_disc, 0.5, alternative='two-sided').pvalue) if n_disc > 0 else 1.0
        out['test_type'] = 'mcnemar_exact'
        out['n01'] = n01
        out['n10'] = n10
        out['p_mcnemar'] = p_mc
        out['p_value'] = p_mc
    else:
        if len(diff) >= 2 and np.any(np.abs(diff) > 1e-12):
            try:
                _, p_wilcoxon = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
                p_val = float(p_wilcoxon)
            except ValueError:
                p_val = 1.0
        else:
            p_val = 1.0
        out['test_type'] = 'wilcoxon'
        out['p_wilcoxon'] = p_val
        out['p_value'] = p_val
    return out


def summarize_subset(records: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in records:
        if r.get('status') != 'OK':
            continue
        r = dict(r)
        if 'wm_risk_hit_and_solved' not in r:
            r['wm_risk_hit_and_solved'] = bool(r.get('wm_risk_hit', False) and r.get('oracle_solved', False))
        k = (str(r['ego_planner']), str(r['group_name']))
        by_key.setdefault(k, {})[str(r['scenario_id'])] = r

    groups_out: dict[str, Any] = {}
    for (ep, gname), s_map in sorted(by_key.items()):
        sids = sorted(s_map.keys())
        rows = [s_map[s] for s in sids]
        metrics_out = {}
        for m in KEY_METRICS:
            vals = [float(r[m]) for r in rows if m in r and r[m] is not None]
            if vals:
                metrics_out[m] = bootstrap_ci(np.asarray(vals), n_boot=n_boot, seed=seed)
        # Aggregate realism JSD vs Log-Replay across all scenes in this group & audit mask equality
        jsd_out: dict[str, Any] = {}
        mask_matched_all = True
        for hkey, label in (('speed_hist', 'jsd_speed'), ('accel_hist', 'jsd_accel'), ('jerk_hist', 'jsd_jerk')):
            sim_sum = np.sum([np.asarray(r['sim_bg_hists'][hkey], dtype=np.float64) for r in rows if 'sim_bg_hists' in r], axis=0)
            log_sum = np.sum([np.asarray(r['log_bg_hists'][hkey], dtype=np.float64) for r in rows if 'log_bg_hists' in r], axis=0)
            jsd_out[label] = jensen_shannon_divergence(sim_sum, log_sum)
            jsd_out[f'{label}_sim_n'] = int(sim_sum.sum())
            jsd_out[f'{label}_log_n'] = int(log_sum.sum())
            if int(sim_sum.sum()) != int(log_sum.sum()):
                mask_matched_all = False
        jsd_out['mask_matched'] = mask_matched_all
        # Outcome counts
        outcomes: dict[str, int] = {}
        for r in rows:
            oc = str(r.get('oracle_outcome', 'UNKNOWN'))
            outcomes[oc] = outcomes.get(oc, 0) + 1
        groups_out[f'{ep}|{gname}'] = {
            'ego_planner': ep,
            'group_name': gname,
            'n_scenes': len(rows),
            'metrics': metrics_out,
            'realism_jsd': jsd_out,
            'outcomes': outcomes,
        }

    # Automatic paired comparisons within each ego_planner
    paired_out: dict[str, Any] = {}
    planners = sorted({ep for ep, _ in by_key})
    for ep in planners:
        gnames = [g for p, g in sorted(by_key) if p == ep]
        cbf_groups = [g for g in gnames if 'cosolv_cbf' in g and g.startswith('cfm')]
        for cbf_g in cbf_groups:
            suffix = cbf_g.split('cosolv_cbf')[-1]
            for other_prefix in ('cfm_e8_soft_penalty', 'cfm_e8_hard_coll', 'cfm_e8_unguided', 'vbd_ddim8_cosolv_cbf', 'vbd_ddim8_unguided', 'vbd_ddpm50_unguided'):
                cand = other_prefix + suffix if other_prefix.endswith(('soft_penalty', 'hard_coll', 'cosolv_cbf')) else other_prefix
                if cand in gnames:
                    pair_key = f'{ep}|{cbf_g}__vs__{cand}'
                    paired_out[pair_key] = {
                        m: paired_comparison(by_key[(ep, cbf_g)], by_key[(ep, cand)], m, n_boot=n_boot, seed=seed)
                        for m in ('wm_risk_hit', 'wm_risk_hit_and_solved', 'wm_ego_collision', 'wm_ego_safe',
                                  'wm_episode_success', 'oracle_solved',
                                  'leader_win_collision', 'ctrl_bg_win_collision', 'all_bg_collision',
                                  'wm_min_ego_clearance_m', 'e2e_ms_per_step')
                    }
                    paired_out[pair_key]['common_safe_ego_clearance_m'] = common_safe_clearance_comparison(
                        by_key[(ep, cbf_g)], by_key[(ep, cand)], n_boot=n_boot, seed=seed
                    )
    return {'groups': groups_out, 'paired': paired_out}


def render_markdown(summary: dict[str, Any]) -> str:
    lines = ['# Step 5/6 Formal Evaluation Statistical Summary\n']
    split_titles = {
        'all_scenes': 'all_scenes',
        'high_conflict_top33': 'high_density_multiagent_top33 (vehicle-count-dominated Top-33%)',
        'log_close_dist_top33': 'log_close_dist_top33 (post-hoc closest log-future distance Top-33%)',
    }
    for split_name in ('all_scenes', 'high_conflict_top33', 'log_close_dist_top33'):
        if split_name not in summary:
            continue
        blk = summary[split_name]
        any_unmatched = any(not g['realism_jsd'].get('mask_matched', True) for g in blk['groups'].values())
        lines.append(f'## {split_titles[split_name]}\n')
        if any_unmatched:
            lines.append('> **Note on JSD**: Computed over separately valid controlled-vehicle frames in simulation vs. log-replay (unmatched frame counts; descriptive only).\n')
        lines.append(
            '| Planner | Group | N | RiskHit (<2m) ↑ | Risk&Solv ↑ | WM Ego Coll ↓ | WM Ego Safe ↑ | Solved ↑ | '
            'Leader-Win BG ↓ | Ctrl-Win BG ↓ | All BG ↓ | JSD(v/a/j) ↓ | Guide ms (p50/p95) | E2E ms/step |'
        )
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for _, g in blk['groups'].items():
            m = g['metrics']
            def _fmt(k: str, pct: bool = True) -> str:
                if k not in m:
                    return '-'
                d = m[k]
                if pct:
                    return f"{d['mean']*100:.1f}% [{d['ci_low']*100:.1f},{d['ci_high']*100:.1f}]"
                return f"{d['mean']:.2f} [{d['ci_low']:.2f},{d['ci_high']:.2f}]"
            jsd = g['realism_jsd']
            jsd_str = f"{jsd['jsd_speed']:.3f}/{jsd['jsd_accel']:.3f}/{jsd['jsd_jerk']:.3f}"
            if not jsd.get('mask_matched', True):
                jsd_str += '*'
            g50 = m.get('guidance_ms_p50', {}).get('mean', 0.0)
            g95 = m.get('guidance_ms_p95', {}).get('mean', 0.0)
            e2e = m.get('e2e_ms_per_step', {}).get('mean', 0.0)
            lines.append(
                f"| {g['ego_planner']} | `{g['group_name']}` | {g['n_scenes']} | "
                f"{_fmt('wm_risk_hit')} | {_fmt('wm_risk_hit_and_solved')} | "
                f"{_fmt('wm_ego_collision')} | {_fmt('wm_ego_safe')} | {_fmt('oracle_solved')} | "
                f"{_fmt('leader_win_collision')} | {_fmt('ctrl_bg_win_collision')} | {_fmt('all_bg_collision')} | "
                f"{jsd_str} | {g50:.1f}/{g95:.1f} | {e2e:.1f} |"
            )
        lines.append('')
        if blk['paired']:
            lines.append('### Key Paired Comparisons (95% Bootstrap CI, Exact McNemar / Wilcoxon p-value)\n')
            lines.append('| Comparison | Metric | Test | N | A | B | Diff (A−B) [95% CI] | Cohen dz | p |')
            lines.append('|---|---|---|---:|---:|---:|---|---:|---:|')
            for pkey, pmetrics in blk['paired'].items():
                for met in (
                    'wm_risk_hit', 'wm_risk_hit_and_solved', 'wm_ego_collision', 'oracle_solved',
                    'leader_win_collision', 'ctrl_bg_win_collision', 'wm_min_ego_clearance_m', 'common_safe_ego_clearance_m',
                ):
                    d = pmetrics.get(met, {})
                    if not d.get('n_paired'):
                        continue
                    lines.append(
                        f"| `{pkey}` | `{met}` | {d.get('test_type', 'wilcoxon')} | {d['n_paired']} | {d['mean_a']:.3f} | {d['mean_b']:.3f} | "
                        f"{d['diff_a_minus_b']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | "
                        f"{d['cohen_dz']:+.2f} | {d.get('p_value', 1.0):.4f} |"
                    )
            lines.append('')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Analyze Step 5 JSONL results with Paired Bootstrap 95% CI & JSD')
    ap.add_argument('--jsonl', type=Path, required=True)
    ap.add_argument('--id-json', type=Path, default=Path(__file__).resolve().parents[1] / 'splits/val_300_interactive_ids.json')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261225)
    ap.add_argument('--out-json', type=Path, default=None)
    ap.add_argument('--out-md', type=Path, default=None)
    args = ap.parse_args()

    records = []
    with args.jsonl.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f'Empty JSONL: {args.jsonl}')

    out: dict[str, Any] = {
        'n_records': len(records),
        'all_scenes': summarize_subset(records, args.n_boot, args.seed),
    }

    # Stratification on full 300-scene suites (skip double-slicing when input already has <= 100 scenes)
    if args.id_json.exists():
        id_data = json.loads(args.id_json.read_text(encoding='utf-8'))
        score_map = {str(item['scenario_id']): float(item['score']) for item in id_data.get('selected', [])}
        dist_map = {
            str(item['scenario_id']): float(item.get('ego_future_min_distance_m', 1e9))
            for item in id_data.get('selected', [])
        }
        present_ids = sorted({str(r['scenario_id']) for r in records if str(r['scenario_id']) in score_map})
        if len(present_ids) >= 150:
            k_hi = max(1, int(math.ceil(len(present_ids) / 3.0)))
            hi_ids = set(sorted(present_ids, key=lambda s: score_map[s], reverse=True)[:k_hi])
            hi_records = [r for r in records if str(r['scenario_id']) in hi_ids]
            out['high_conflict_top33'] = summarize_subset(hi_records, args.n_boot, args.seed)
            out['high_conflict_ids'] = sorted(hi_ids)

            # Post-hoc closest log-future-distance Top-33% stratification
            close_ids = set(sorted(present_ids, key=lambda s: (dist_map[s], s))[:k_hi])
            close_records = [r for r in records if str(r['scenario_id']) in close_ids]
            out['log_close_dist_top33'] = summarize_subset(close_records, args.n_boot, args.seed)
            out['log_close_dist_ids'] = sorted(close_ids)

    out_json = args.out_json or args.jsonl.with_name('summary_stats.json')
    out_md = args.out_md or args.jsonl.with_name('summary_table.md')
    out_json.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    md_text = render_markdown(out)
    out_md.write_text(md_text, encoding='utf-8')
    print(f'Wrote {out_json} and {out_md}')
    print(md_text)


if __name__ == '__main__':
    main()
