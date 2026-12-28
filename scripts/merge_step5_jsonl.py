#!/usr/bin/env python3
"""Safe multi-worker JSONL merger and integrity validator for Step 5 formal evaluations.

Validates:
  - 0 malformed JSON lines
  - 0 non-OK records
  - 0 duplicate (scenario_id, group_name, ego_planner) keys
  - consistent config_hash per (group_name, ego_planner)
  - 100% completion against expected scenario IDs & groups (0 missing entries)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description='Merge and validate multi-process Step 5 results.jsonl files')
    ap.add_argument('--inputs', nargs='+', type=Path, required=True, help='Input results.jsonl paths')
    ap.add_argument('--out', type=Path, required=True, help='Merged output results.jsonl path')
    ap.add_argument('--id-json', type=Path, default=None, help='Optional expected scenario ID list (e.g. val_300_interactive_ids.json)')
    ap.add_argument('--shards', default='all', help='Comma-separated shard filter for --id-json or "all"')
    ap.add_argument('--expected-groups', default='', help='Optional comma-separated expected group_name list')
    ap.add_argument('--expected-planners', default='', help='Optional comma-separated expected ego_planner list')
    ap.add_argument('--allow-incomplete', action='store_true', help='Do not fail exit code if missing entries remain')
    args = ap.parse_args()

    records: list[dict] = []
    seen_keys: dict[tuple[str, str, str], str] = {}
    config_hashes_by_gp: dict[tuple[str, str], set[str]] = {}
    invalid_lines: list[tuple[str, int, str]] = []
    non_ok_rows: int = 0
    duplicate_keys: list[tuple[str, str, str]] = []

    for inp in args.inputs:
        if not inp.exists():
            raise FileNotFoundError(f'Missing input JSONL: {inp}')
        with inp.open('r', encoding='utf-8') as f:
            for lineno, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    invalid_lines.append((str(inp), lineno, str(e)))
                    continue
                if rec.get('status') != 'OK':
                    non_ok_rows += 1
                    continue
                key = (str(rec['scenario_id']), str(rec['group_name']), str(rec['ego_planner']))
                if key in seen_keys:
                    duplicate_keys.append(key)
                    continue
                seen_keys[key] = str(inp)
                gp = (str(rec['group_name']), str(rec['ego_planner']))
                config_hashes_by_gp.setdefault(gp, set()).add(str(rec.get('config_hash', '')))
                records.append(rec)

    hash_conflicts = {
        f'{g}|{p}': sorted(hs) for (g, p), hs in config_hashes_by_gp.items() if len(hs) > 1
    }

    expected_ids: list[str] = []
    if args.id_json is not None and args.id_json.exists():
        id_data = json.loads(args.id_json.read_text(encoding='utf-8'))
        allowed_shards = None if args.shards == 'all' else {s.strip() for s in args.shards.split(',') if s.strip()}
        for item in id_data.get('selected', []):
            if allowed_shards is not None and str(item.get('shard')) not in allowed_shards:
                continue
            expected_ids.append(str(item['scenario_id']))
    else:
        expected_ids = sorted({str(r['scenario_id']) for r in records})

    exp_groups = [g.strip() for g in args.expected_groups.split(',') if g.strip()] or sorted({str(r['group_name']) for r in records})
    exp_planners = [p.strip() for p in args.expected_planners.split(',') if p.strip()] or sorted({str(r['ego_planner']) for r in records})

    missing_keys = [
        (sid, g, p)
        for sid in expected_ids
        for g in exp_groups
        for p in exp_planners
        if (sid, g, p) not in seen_keys
    ]
    total_expected = len(expected_ids) * len(exp_groups) * len(exp_planners)
    completion_rate = (len(seen_keys) / total_expected) if total_expected > 0 else 1.0

    report = {
        'inputs': [str(p) for p in args.inputs],
        'out_jsonl': str(args.out),
        'total_valid_records': len(records),
        'invalid_json_lines': len(invalid_lines),
        'non_ok_rows': non_ok_rows,
        'duplicate_keys': len(duplicate_keys),
        'config_hash_conflicts': hash_conflicts,
        'expected_scenes': len(expected_ids),
        'expected_groups': exp_groups,
        'expected_planners': exp_planners,
        'total_expected': total_expected,
        'missing_count': len(missing_keys),
        'completion_rate': round(completion_rate, 6),
        'missing_sample': missing_keys[:10],
    }

    passed = (
        len(invalid_lines) == 0
        and non_ok_rows == 0
        and len(duplicate_keys) == 0
        and len(hash_conflicts) == 0
        and (args.allow_incomplete or len(missing_keys) == 0)
    )
    report['integrity_passed'] = passed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic sort by (scenario_id, ego_planner, group_name)
    records.sort(key=lambda r: (str(r['scenario_id']), str(r['ego_planner']), str(r['group_name'])))
    with args.out.open('w', encoding='utf-8') as fout:
        for r in records:
            fout.write(json.dumps(r, allow_nan=False) + '\n')

    rep_path = args.out.with_name('merge_report.json')
    rep_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
