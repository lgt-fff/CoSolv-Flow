#!/usr/bin/env python3
"""Create flat symlink datasets and a reproducible interaction-ranked val list."""
from __future__ import annotations
import argparse, json, pickle, random, statistics
from pathlib import Path
import numpy as np

def scene_files(root: Path, split: str) -> list[Path]:
    return sorted(root.glob(f"{split}-*/processed/*.pkl"))

def link_split(target: Path, selected: list[Path]) -> int:
    target.mkdir(parents=True, exist_ok=True)
    wanted = {p.name: p for p in selected}
    for old in target.iterdir():
        if old.is_symlink() and old.name not in wanted:
            old.unlink()
    for name, src in wanted.items():
        dst = target / name
        if dst.is_symlink() and dst.resolve() == src.resolve():
            continue
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Refusing to replace non-matching entry: {dst}")
        dst.symlink_to(src.resolve())
    return len(wanted)

def interaction_record(path: Path) -> dict:
    with path.open("rb") as f: d = pickle.load(f)
    hist, fut, types = np.asarray(d["agents_history"]), np.asarray(d["agents_future"]), np.asarray(d["agents_type"])
    valid_h = np.any(np.isfinite(hist[..., :2]) & (hist[..., :2] != 0), axis=(1, 2))
    valid_f = np.any(np.isfinite(fut[..., :2]) & (fut[..., :2] != 0), axis=(1, 2))
    vehicles = (types == 1) & valid_h
    # Map Waymax's explicit SDC object slot through agents_id. The packed
    # arrays are distance-selected and sorted, so their slots need not match
    # the original simulator-state object slots.
    raw = d.get("scenario_raw")
    sdc_mask = np.asarray(raw.object_metadata.is_sdc, dtype=bool) if raw is not None else np.array([], dtype=bool)
    sdc_indices = np.flatnonzero(sdc_mask)
    packed_ids = np.asarray(d.get("agents_id", []))
    packed_ego = np.flatnonzero(packed_ids == sdc_indices[0]) if len(sdc_indices) else np.array([], dtype=int)
    if len(packed_ego) and int(packed_ego[0]) < len(vehicles):
        ego = int(packed_ego[0])
    else:
        ego = int(np.flatnonzero(vehicles)[0]) if np.any(vehicles) else 0
    others = np.flatnonzero(vehicles & valid_f); others = others[others != ego]
    ego_future = fut[ego]
    ego_mask = np.isfinite(ego_future[:, :2]).all(axis=1) & np.any(ego_future[:, :2] != 0, axis=1)
    min_dist = float("inf")
    for i in others:
        xy = fut[i, :, :2]
        mask = ego_mask & np.isfinite(xy).all(axis=1) & np.any(xy != 0, axis=1)
        if np.any(mask): min_dist = min(min_dist, float(np.min(np.linalg.norm(ego_future[mask, :2] - xy[mask], axis=-1))))
    yaw = hist[ego, :, 2]; yaw = yaw[np.isfinite(yaw)]
    delta = np.diff(yaw) if len(yaw) > 1 else np.array([])
    delta = np.arctan2(np.sin(delta), np.cos(delta))
    yaw_change = float(np.sum(np.abs(delta)))
    count = int(np.sum(vehicles)); proximity = 0.0 if not np.isfinite(min_dist) else 1.0 / (0.5 + min_dist)
    score = float(count + 10.0 * proximity + yaw_change)
    return {"scenario_id": str(d["scenario_id"]), "file": path.name, "shard": path.parents[1].name, "valid_vehicle_count": count,
            "ego_future_min_distance_m": None if not np.isfinite(min_dist) else min_dist,
            "ego_history_heading_abs_change_rad": yaw_change, "score": score}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/mnt/d/womd_data/waymo_v1.2_vbd"))
    ap.add_argument("--flat-root", type=Path, default=Path("/mnt/d/womd_data/vbd_flat"))
    ap.add_argument("--docs", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args(); train = scene_files(a.data_root, "train"); val = scene_files(a.data_root, "validation")
    if not train or not val: raise SystemExit(f"No preprocessed data found: train={len(train)}, val={len(val)}")
    rng = random.Random(a.seed); train100 = sorted(rng.sample(train, min(100, len(train)))); val100 = sorted(rng.sample(val, min(100, len(val))))
    counts = {"train_100": link_split(a.flat_root / "train_100", train100),
              "train_2360": link_split(a.flat_root / "train_2360", train), "val_100": link_split(a.flat_root / "val_100", val100)}
    ranked = sorted((interaction_record(p) for p in val), key=lambda x: (-x["score"], x["scenario_id"]))
    top = ranked[:min(300, len(ranked))]; dist = {}
    for key in ("valid_vehicle_count", "ego_future_min_distance_m", "ego_history_heading_abs_change_rad", "score"):
        vals = [r[key] for r in ranked if r[key] is not None]
        dist[key] = {"n": len(vals), "min": min(vals), "median": statistics.median(vals), "max": max(vals)} if vals else {"n": 0}
    payload = {"seed": a.seed, "total_validation_scenes": len(ranked), "selected_scenes": len(top),
        "ranking_rule": "score = valid_vehicle_count + 10/(0.5 + ego_future_min_distance_m) + ego_history_heading_abs_change_rad; no-neighbor distance contributes 0; lower distance raises priority; history heading variation is a proxy, not a lane-change label.",
        "statistics_all_validation": dist, "selected": top}
    a.docs.mkdir(parents=True, exist_ok=True); out = a.docs / "val_300_interactive_ids.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"train_total": len(train), "val_total": len(val), "links": counts, "ranking_json": str(out), "selected": len(top)}, ensure_ascii=False))

if __name__ == "__main__": main()
