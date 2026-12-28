"""Differentiable compact 3-circle vehicle geometry, cached/cropped Waymax road-edge SDF, and local Frenet frame."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def _as_tensor(x: Any, device=None, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device if device is not None else x.device, dtype=dtype if dtype is not None else x.dtype)
    arr = np.asarray(x)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.as_tensor(arr, device=device, dtype=dtype)


def extract_sdc_state(state: Any) -> tuple[int, float, float, float, float, float, float, float, float]:
    """Return (sdc_idx, x, y, yaw, vx, vy, length, width, z) for a Waymax state or dict."""
    if isinstance(state, dict):
        return (
            int(state.get('sdc_idx', 0)),
            float(state.get('x', 0.0)),
            float(state.get('y', 0.0)),
            float(state.get('yaw', 0.0)),
            float(state.get('vx', state.get('vel_x', 0.0))),
            float(state.get('vy', state.get('vel_y', 0.0))),
            float(state.get('length', 4.5)),
            float(state.get('width', 1.8)),
            float(state.get('z', 0.0)),
        )
    meta = getattr(state, 'object_metadata', None)
    if meta is not None and hasattr(meta, 'is_sdc'):
        sdc_mask = np.asarray(meta.is_sdc, dtype=bool).reshape(-1)
        sdc_idx = int(np.flatnonzero(sdc_mask)[0]) if sdc_mask.any() else 0
    else:
        sdc_idx = 0
    traj = getattr(state, 'current_sim_trajectory', state)

    def _val(name: str, default: float = 0.0) -> float:
        raw = getattr(traj, name, None)
        if raw is None:
            return default
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 0:
            return float(arr)
        if arr.ndim >= 2:
            return float(arr[sdc_idx, 0])
        return float(arr[sdc_idx])

    return (
        sdc_idx,
        _val('x', 0.0),
        _val('y', 0.0),
        _val('yaw', 0.0),
        _val('vel_x', 0.0),
        _val('vel_y', 0.0),
        max(_val('length', 4.5), 0.5),
        max(_val('width', 1.8), 0.5),
        _val('z', 0.0),
    )


def three_circle_centers_and_radii(
    xy: torch.Tensor,
    yaw: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate each rectangular vehicle (L, W) by 3 compact flush-fitting circles.

    For standard vehicles (L <= 3*W):
      - radius r = W / 2, longitudinal offsets {-delta, 0, +delta} with delta = max((L - W)/2, 0).
      - Exact bumper-to-bumper (delta + r = L/2) and exact side-to-side (r = W/2) clearance
        with zero lateral/longitudinal overhang inflation!
    For elongated vehicles (L > 3*W, e.g., buses/trucks):
      - smoothly switches to delta = L / 3, r = max(W/2, L/6) so the 3 disks stay connected.

    Returns:
        centers: [..., 3, 2]
        radius:  [...]
    """
    xy = _as_tensor(xy)
    device, dtype = xy.device, xy.dtype
    yaw = _as_tensor(yaw, device=device, dtype=dtype)
    length = _as_tensor(length, device=device, dtype=dtype)
    width = _as_tensor(width, device=device, dtype=dtype)

    lead_shape = xy.shape[:-1]
    yaw = yaw.expand(lead_shape)
    length = length.expand(lead_shape)
    width = width.expand(lead_shape)

    elongated = length > (3.0 * width)
    delta_std = torch.clamp((length - width) * 0.5, min=0.0)
    delta = torch.where(elongated, length / 3.0, delta_std)
    radius = torch.where(elongated, torch.maximum(width * 0.5, length / 6.0), width * 0.5)

    offsets = torch.stack((-delta, torch.zeros_like(delta), delta), dim=-1)  # [..., 3]
    heading = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)          # [..., 2]
    centers = xy.unsqueeze(-2) + offsets.unsqueeze(-1) * heading.unsqueeze(-2)
    return centers, radius


def pairwise_three_circle_clearance(
    xy_a: torch.Tensor,
    yaw_a: torch.Tensor,
    len_a: torch.Tensor,
    wid_a: torch.Tensor,
    xy_b: torch.Tensor,
    yaw_b: torch.Tensor,
    len_b: torch.Tensor,
    wid_b: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute exact differentiable minimum signed surface clearance across all 3x3 circle pairs.

    Positive values denote free clearance (meters); negative values denote penetration.
    """
    ca, ra = three_circle_centers_and_radii(xy_a, yaw_a, len_a, wid_a)
    cb, rb = three_circle_centers_and_radii(xy_b, yaw_b, len_b, wid_b)
    diff = ca.unsqueeze(-2) - cb.unsqueeze(-3)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + float(eps))
    surface = dist - (ra.unsqueeze(-1).unsqueeze(-1) + rb.unsqueeze(-1).unsqueeze(-1))
    return surface.amin(dim=(-2, -1))


def bbox_corners_torch(
    xy: torch.Tensor,
    yaw: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
) -> torch.Tensor:
    """Return 4 bounding box corners [..., 4, 2] matching Waymax geometry."""
    lead_shape = xy.shape[:-1]
    yaw = yaw.expand(lead_shape)
    hl = (length * 0.5).expand(lead_shape)
    hw = (width * 0.5).expand(lead_shape)
    c, s = torch.cos(yaw), torch.sin(yaw)
    lc, ls = hl * c, hl * s
    wc, ws = hw * c, hw * s
    dx = torch.stack((lc + ws, lc - ws, -lc - ws, -lc + ws), dim=-1)
    dy = torch.stack((ls - wc, ls + wc, -ls + wc, -ls - wc), dim=-1)
    return xy.unsqueeze(-2) + torch.stack((dx, dy), dim=-1)


class RoadGraphSDF:
    """Per-scenario cached & locally croppable differentiable signed distance to Waymax road edges.

    Sign convention strictly matches Waymax `OffroadMetric` / `is_offroad`:
      - negative (< 0): on-road (inside legal road boundary)
      - positive (> 0): off-road (outside road edge / median)
    """

    def __init__(
        self,
        state_or_points: Any,
        device: str | torch.device = 'cpu',
        z_stretch: float = 2.0,
        _precomputed: dict[str, torch.Tensor] | None = None,
    ):
        self.device = torch.device(device)
        self.z_stretch = float(z_stretch)
        self._parent_sdf: RoadGraphSDF | None = None
        self._crop_center: torch.Tensor | None = None
        self._crop_radius: float | None = None
        self.last_out_of_crop: bool = False
        if _precomputed is not None:
            self.edge_xy = _precomputed['edge_xy'].to(self.device)
            self.edge_z = _precomputed['edge_z'].to(self.device)
            self.edge_dir = _precomputed['edge_dir'].to(self.device)
            self.prior_dir = _precomputed['prior_dir'].to(self.device)
            self.prior_same = _precomputed['prior_same'].to(self.device)
            self.num_edges = int(self.edge_xy.shape[0])
            self._parent_sdf = _precomputed.get('parent_sdf')
            self._crop_center = _precomputed.get('crop_center')
            if self._crop_center is not None:
                self._crop_center = self._crop_center.to(self.device)
            self._crop_radius = _precomputed.get('crop_radius')
            return

        rg = getattr(state_or_points, 'roadgraph_points', state_or_points)
        xy_raw = getattr(rg, 'xy', None)
        if xy_raw is None:
            x = np.asarray(getattr(rg, 'x', []), dtype=np.float32).reshape(-1)
            y = np.asarray(getattr(rg, 'y', []), dtype=np.float32).reshape(-1)
            xy_np = np.stack((x, y), axis=-1) if len(x) else np.zeros((0, 2), dtype=np.float32)
        else:
            xy_np = np.asarray(xy_raw, dtype=np.float32).reshape(-1, 2)

        n_pts = len(xy_np)
        z_raw = getattr(rg, 'z', None)
        z_np = np.asarray(z_raw, dtype=np.float32).reshape(-1) if z_raw is not None else np.zeros(n_pts, dtype=np.float32)

        valid_raw = getattr(rg, 'valid', None)
        valid_np = np.asarray(valid_raw, dtype=bool).reshape(-1) if valid_raw is not None else np.ones(n_pts, dtype=bool)

        types_raw = getattr(rg, 'types', None)
        if types_raw is not None:
            types_np = np.asarray(types_raw).reshape(-1)
            try:
                from waymax import datatypes as wm_dt
                is_edge = np.asarray(wm_dt.is_road_edge(types_np), dtype=bool).reshape(-1)
            except Exception:
                is_edge = (types_np == 15) | (types_np == 16)
        else:
            is_edge = np.ones(n_pts, dtype=bool)

        dir_raw = getattr(rg, 'dir_xy', None)
        if dir_raw is not None:
            dir_np = np.asarray(dir_raw, dtype=np.float32).reshape(-1, 2)
        else:
            dir_x = getattr(rg, 'dir_x', None)
            dir_y = getattr(rg, 'dir_y', None)
            if dir_x is not None and dir_y is not None:
                dir_np = np.stack((np.asarray(dir_x, dtype=np.float32).reshape(-1),
                                   np.asarray(dir_y, dtype=np.float32).reshape(-1)), axis=-1)
            else:
                dir_np = np.zeros_like(xy_np)
                if n_pts > 1:
                    diffs = np.diff(xy_np, axis=0)
                    norms = np.linalg.norm(diffs, axis=-1, keepdims=True).clip(min=1e-6)
                    dir_np[:-1] = diffs / norms
                    dir_np[-1] = dir_np[-2]
                elif n_pts == 1:
                    dir_np[0] = [1.0, 0.0]

        ids_raw = getattr(rg, 'ids', None)
        ids_np = np.asarray(ids_raw, dtype=np.int64).reshape(-1) if ids_raw is not None else np.zeros(n_pts, dtype=np.int64)

        prior_idx_full = np.maximum(0, np.arange(n_pts, dtype=np.int64) - 1)
        prior_same_full = (ids_np == ids_np[prior_idx_full]) & valid_np[prior_idx_full] & is_edge[prior_idx_full]
        prior_dir_full = dir_np[prior_idx_full]

        keep = valid_np & is_edge & (np.linalg.norm(dir_np, axis=-1) > 1e-6)
        self.edge_xy = torch.from_numpy(xy_np[keep].copy()).to(self.device, dtype=torch.float32)
        self.edge_z = torch.from_numpy(z_np[keep].copy()).to(self.device, dtype=torch.float32)
        self.edge_dir = torch.from_numpy(dir_np[keep].copy()).to(self.device, dtype=torch.float32)
        self.prior_dir = torch.from_numpy(prior_dir_full[keep].copy()).to(self.device, dtype=torch.float32)
        self.prior_same = torch.from_numpy(prior_same_full[keep].copy()).to(self.device, dtype=torch.bool)
        self.num_edges = int(self.edge_xy.shape[0])

    @staticmethod
    def recommended_crop_radius(
        speed_mps: float,
        horizon_s: float = 4.0,
        length: float = 5.0,
        margin_m: float = 20.0,
        min_radius: float = 65.0,
        a_max: float = 3.0,
    ) -> float:
        """Dynamic crop radius covering full reachable distance + vehicle half-length + safety margin."""
        v = max(0.0, float(speed_mps))
        h = max(0.0, float(horizon_s))
        reach = v * h + 0.5 * float(a_max) * (h ** 2) + 0.5 * max(float(length), 4.5) + float(margin_m)
        return float(max(min_radius, reach))

    def to(self, device: str | torch.device) -> 'RoadGraphSDF':
        dev = torch.device(device)
        if dev != self.device:
            self.device = dev
            self.edge_xy = self.edge_xy.to(dev)
            self.edge_z = self.edge_z.to(dev)
            self.edge_dir = self.edge_dir.to(dev)
            self.prior_dir = self.prior_dir.to(dev)
            self.prior_same = self.prior_same.to(dev)
            if self._crop_center is not None:
                self._crop_center = self._crop_center.to(dev)
        return self

    def crop_local(self, center_xy: torch.Tensor | np.ndarray, radius: float = 60.0) -> 'RoadGraphSDF':
        """Return a fast local view containing road edges within `radius` m of `center_xy` with parent fallback."""
        if self.num_edges == 0:
            return self
        parent = self._parent_sdf if self._parent_sdf is not None else self
        c = _as_tensor(center_xy, device=parent.device, dtype=torch.float32).reshape(1, 2)
        sq = ((parent.edge_xy - c) ** 2).sum(dim=-1)
        mask = sq <= float(radius) ** 2
        if not bool(mask.any()):
            return parent
        return RoadGraphSDF(
            None,
            device=parent.device,
            z_stretch=parent.z_stretch,
            _precomputed={
                'edge_xy': parent.edge_xy[mask],
                'edge_z': parent.edge_z[mask],
                'edge_dir': parent.edge_dir[mask],
                'prior_dir': parent.prior_dir[mask],
                'prior_same': parent.prior_same[mask],
                'parent_sdf': parent,
                'crop_center': c.detach().clone(),
                'crop_radius': float(radius),
            },
        )

    def signed_distance_points(
        self,
        xy_points: torch.Tensor | np.ndarray,
        z_points: torch.Tensor | np.ndarray | float | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Signed distance for arbitrary [..., 2] points (negative=onroad, positive=offroad)."""
        q = _as_tensor(xy_points, device=self.device, dtype=torch.float32)
        lead_shape = q.shape[:-1]
        if self.num_edges == 0 or q.numel() == 0:
            return torch.zeros(lead_shape, device=q.device, dtype=q.dtype)

        q_flat = q.reshape(-1, 2)
        if z_points is not None:
            z_t = _as_tensor(z_points, device=self.device, dtype=torch.float32)
            z_flat = z_t.expand(lead_shape).reshape(-1)
        else:
            z_flat = None

        out_chunks = []
        n_q = q_flat.shape[0]
        for start in range(0, n_q, chunk_size):
            end = min(start + chunk_size, n_q)
            qc = q_flat[start:end]
            diff_xy = self.edge_xy.unsqueeze(0) - qc.unsqueeze(1)
            sq_dist = (diff_xy * diff_xy).sum(dim=-1)
            if z_flat is not None:
                dz = (self.edge_z.unsqueeze(0) - z_flat[start:end].unsqueeze(1)) * self.z_stretch
                sq_dist = sq_dist + dz * dz

            nearest = torch.argmin(sq_dist, dim=-1)
            near_xy = self.edge_xy[nearest]
            near_dir = self.edge_dir[nearest]
            prior_dir = self.prior_dir[nearest]
            same_curve = self.prior_same[nearest]

            vec = qc - near_xy
            cross_cur = vec[:, 0] * near_dir[:, 1] - vec[:, 1] * near_dir[:, 0]
            cross_pri = vec[:, 0] * prior_dir[:, 1] - vec[:, 1] * prior_dir[:, 0]
            chosen = torch.where(same_curve & (cross_pri < cross_cur), cross_pri, cross_cur)
            sign = torch.sign(chosen)
            unsigned = torch.sqrt((vec * vec).sum(dim=-1) + 1e-8)
            out_chunks.append(unsigned * sign)

        return torch.cat(out_chunks, dim=0).reshape(lead_shape)

    def signed_distance_bboxes_checked(
        self,
        xy: torch.Tensor | np.ndarray,
        yaw: torch.Tensor | np.ndarray,
        length: torch.Tensor | np.ndarray | float,
        width: torch.Tensor | np.ndarray | float,
        z: torch.Tensor | np.ndarray | float | None = None,
        chunk_size: int = 512,
        crop_guard_m: float = 10.0,
        fallback_full: bool = True,
    ) -> tuple[torch.Tensor, bool]:
        """Compute bbox signed distance while checking whether queries approach/exceed the local crop boundary."""
        xy_t = _as_tensor(xy, device=self.device, dtype=torch.float32)
        out_of_crop = False
        if self._crop_center is not None and self._crop_radius is not None and xy_t.numel() > 0:
            max_dist = float(torch.linalg.vector_norm(xy_t.reshape(-1, 2) - self._crop_center, dim=-1).max().item())
            if max_dist > max(0.0, self._crop_radius - float(crop_guard_m)):
                out_of_crop = True
                self.last_out_of_crop = True
                if fallback_full and self._parent_sdf is not None:
                    self._parent_sdf.to(self.device)
                    sd = self._parent_sdf.signed_distance_bboxes(xy_t, yaw, length, width, z=z, chunk_size=chunk_size)
                    return sd, True
        self.last_out_of_crop = out_of_crop
        sd = self.signed_distance_bboxes(xy_t, yaw, length, width, z=z, chunk_size=chunk_size)
        return sd, out_of_crop

    def signed_distance_bboxes(
        self,
        xy: torch.Tensor | np.ndarray,
        yaw: torch.Tensor | np.ndarray,
        length: torch.Tensor | np.ndarray | float,
        width: torch.Tensor | np.ndarray | float,
        z: torch.Tensor | np.ndarray | float | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Max signed distance over the 4 vehicle bounding-box corners (matches Waymax `is_offroad`)."""
        xy_t = _as_tensor(xy, device=self.device, dtype=torch.float32)
        yaw_t = _as_tensor(yaw, device=self.device, dtype=torch.float32)
        len_t = _as_tensor(length, device=self.device, dtype=torch.float32)
        wid_t = _as_tensor(width, device=self.device, dtype=torch.float32)
        corners = bbox_corners_torch(xy_t, yaw_t, len_t, wid_t)
        if z is not None:
            z_t = _as_tensor(z, device=self.device, dtype=torch.float32).expand(xy_t.shape[:-1]).unsqueeze(-1).expand_as(corners[..., 0])
        else:
            z_t = None
        corner_sd = self.signed_distance_points(corners, z_points=z_t, chunk_size=chunk_size)
        return corner_sd.amax(dim=-1)


@dataclass
class LocalFrenetFrame:
    """Smooth single-lane local Frenet reference centerline built from Waymo roadgraph polylines."""

    origin: np.ndarray
    yaw0: float
    xy: np.ndarray
    tangent: np.ndarray
    s: np.ndarray

    @classmethod
    def from_state(cls, state: Any, min_length: float = 120.0, back_length: float = 15.0) -> 'LocalFrenetFrame':
        _, x0, y0, yaw0, _, _, _, _, _ = extract_sdc_state(state)
        cur = np.array([x0, y0], dtype=np.float64)
        h0 = np.array([math.cos(yaw0), math.sin(yaw0)], dtype=np.float64)

        rg = getattr(state, 'roadgraph_points', state)
        pts_raw = getattr(rg, 'xy', None)
        chain_pts = None

        if pts_raw is not None:
            xy_all = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 2)
            valid_all = np.asarray(getattr(rg, 'valid', np.ones(len(xy_all), bool)), dtype=bool).reshape(-1)
            types_raw = getattr(rg, 'types', None)
            if types_raw is not None:
                types_all = np.asarray(types_raw).reshape(-1)
                lane_mask = (types_all == 1) | (types_all == 2)
                if not (valid_all & lane_mask).any():
                    lane_mask = (types_all == 1) | (types_all == 2) | (types_all == 3)
                valid_all = valid_all & lane_mask

            dir_raw = getattr(rg, 'dir_xy', None)
            dir_all = np.asarray(dir_raw, dtype=np.float64).reshape(-1, 2) if dir_raw is not None else None
            ids_raw = getattr(rg, 'ids', None)
            ids_all = np.asarray(ids_raw, dtype=np.int64).reshape(-1) if ids_raw is not None else np.zeros(len(xy_all), dtype=np.int64)

            if valid_all.any():
                valid_idx = np.flatnonzero(valid_all)
                polylines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                v_xy = xy_all[valid_idx]
                v_ids = ids_all[valid_idx]
                v_dir = dir_all[valid_idx] if dir_all is not None else None

                order = np.argsort(v_ids, kind='stable')
                s_ids = v_ids[order]
                s_xy = v_xy[order]
                s_dir = v_dir[order] if v_dir is not None else None
                splits = np.flatnonzero(np.diff(s_ids)) + 1
                starts = np.r_[0, splits]
                ends = np.r_[splits, len(s_ids)]
                for a, b in zip(starts, ends):
                    if b - a < 2:
                        continue
                    pid = int(s_ids[a])
                    pxy = s_xy[a:b]
                    if s_dir is not None:
                        pdir = s_dir[a:b]
                        norms = np.linalg.norm(pdir, axis=-1, keepdims=True)
                        if (norms[:, 0] > 1e-4).all():
                            pdir = pdir / norms
                        else:
                            diffs = np.gradient(pxy, axis=0)
                            pdir = diffs / np.linalg.norm(diffs, axis=-1, keepdims=True).clip(min=1e-6)
                    else:
                        diffs = np.gradient(pxy, axis=0)
                        pdir = diffs / np.linalg.norm(diffs, axis=-1, keepdims=True).clip(min=1e-6)
                    polylines[pid] = (pxy, pdir)

                if polylines:
                    best_pid, best_pt_idx, best_cost = None, 0, float('inf')
                    for cos_thresh in (0.5, 0.0, -1.01):
                        for pid, (pxy, pdir) in polylines.items():
                            dists = np.linalg.norm(pxy - cur[None, :], axis=-1)
                            dots = pdir @ h0
                            ok = dots >= cos_thresh
                            if not ok.any():
                                continue
                            costs = np.where(ok, dists + 3.0 * (1.0 - dots), np.inf)
                            j = int(np.argmin(costs))
                            if costs[j] < best_cost:
                                best_cost = float(costs[j])
                                best_pid = pid
                                best_pt_idx = j
                        if best_pid is not None and best_cost < 15.0:
                            break

                    if best_pid is not None:
                        pxy, _ = polylines[best_pid]
                        seg_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pxy, axis=0), axis=-1))]
                        s_here = seg_d[best_pt_idx]
                        start_idx = int(np.searchsorted(seg_d, max(0.0, s_here - back_length)))
                        chain = [pxy[start_idx:]]
                        used = {best_pid}
                        fwd_len = float(seg_d[-1] - s_here)

                        while fwd_len < min_length:
                            tail_pt = chain[-1][-1]
                            tail_seg = chain[-1][-1] - chain[-1][-2] if len(chain[-1]) >= 2 else h0
                            tail_dir = tail_seg / max(float(np.linalg.norm(tail_seg)), 1e-6)

                            nxt_pid, nxt_cost = None, float('inf')
                            for pid, (cxy, cdir) in polylines.items():
                                if pid in used:
                                    continue
                                gap = float(np.linalg.norm(cxy[0] - tail_pt))
                                if gap > 8.0:
                                    continue
                                align = float(cdir[0] @ tail_dir)
                                if align < 0.45:
                                    continue
                                if gap > 0.5 and float(((cxy[0] - tail_pt) / gap) @ tail_dir) < 0.2:
                                    continue
                                cost = gap + 4.0 * (1.0 - align)
                                if cost < nxt_cost:
                                    nxt_cost = cost
                                    nxt_pid = pid
                            if nxt_pid is None:
                                break
                            used.add(nxt_pid)
                            cxy, _ = polylines[nxt_pid]
                            chain.append(cxy)
                            fwd_len += float(np.sum(np.linalg.norm(np.diff(cxy, axis=0), axis=-1)))

                        chain_pts = np.concatenate(chain, axis=0)

        if chain_pts is None or len(chain_pts) < 2:
            steps = np.arange(-back_length, min_length + 1.0, 1.0)
            chain_pts = cur[None, :] + steps[:, None] * h0[None, :]

        keep = np.r_[True, np.linalg.norm(np.diff(chain_pts, axis=0), axis=-1) > 0.05]
        pts = chain_pts[keep]
        if len(pts) < 2:
            steps = np.arange(-back_length, min_length + 1.0, 1.0)
            pts = cur[None, :] + steps[:, None] * h0[None, :]

        ds = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        s = np.r_[0.0, np.cumsum(ds)]
        if s[-1] < min_length + back_length:
            tail_vec = pts[-1] - pts[-2]
            tail_dir = tail_vec / max(float(np.linalg.norm(tail_vec)), 1e-6)
            rem = (min_length + back_length) - s[-1]
            ext_steps = np.arange(1.0, math.ceil(rem) + 2.0, 1.0)
            ext_pts = pts[-1][None, :] + ext_steps[:, None] * tail_dir[None, :]
            pts = np.concatenate((pts, ext_pts), axis=0)
            s = np.r_[s, s[-1] + ext_steps]

        s_grid = np.arange(0.0, s[-1] + 1e-6, 1.0)
        rx = np.interp(s_grid, s, pts[:, 0])
        ry = np.interp(s_grid, s, pts[:, 1])
        rxy = np.stack((rx, ry), axis=-1)
        tang = np.gradient(rxy, axis=0)
        tang = tang / np.linalg.norm(tang, axis=-1, keepdims=True).clip(min=1e-6)
        return cls(origin=cur, yaw0=yaw0, xy=rxy, tangent=tang, s=s_grid)

    def xy_to_frenet(self, xy: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        flat = arr.reshape(-1, 2)
        seg = self.xy[1:] - self.xy[:-1]
        seg_len_sq = (seg * seg).sum(axis=-1).clip(min=1e-9)
        seg_len = np.sqrt(seg_len_sq)
        rel = flat[:, None, :] - self.xy[:-1][None, :, :]
        t = np.clip((rel * seg[None, :, :]).sum(axis=-1) / seg_len_sq[None, :], 0.0, 1.0)
        proj = self.xy[:-1][None, :, :] + t[..., None] * seg[None, :, :]
        dist_sq = ((flat[:, None, :] - proj) ** 2).sum(axis=-1)
        idx = np.argmin(dist_sq, axis=-1)
        rows = np.arange(len(flat))
        closest = proj[rows, idx]
        s_val = self.s[idx] + t[rows, idx] * seg_len[idx]
        tx = seg[idx, 0] / seg_len[idx]
        ty = seg[idx, 1] / seg_len[idx]
        diff = flat - closest
        d_val = -ty * diff[:, 0] + tx * diff[:, 1]
        return np.stack((s_val, d_val), axis=-1).reshape(arr.shape[:-1] + (2,))

    def frenet_to_world(self, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        s_arr, d_arr = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(d, dtype=np.float64))
        s_flat = s_arr.reshape(-1)
        d_flat = d_arr.reshape(-1)

        s_max = self.s[-1]
        s_clamped = np.clip(s_flat, self.s[0], s_max)
        rx = np.interp(s_clamped, self.s, self.xy[:, 0])
        ry = np.interp(s_clamped, self.s, self.xy[:, 1])
        tx = np.interp(s_clamped, self.s, self.tangent[:, 0])
        ty = np.interp(s_clamped, self.s, self.tangent[:, 1])
        tnorm = np.hypot(tx, ty).clip(min=1e-6)
        tx /= tnorm
        ty /= tnorm

        over = np.maximum(0.0, s_flat - s_max)
        under = np.minimum(0.0, s_flat - self.s[0])
        delta_ext = over + under
        rx = rx + delta_ext * tx
        ry = ry + delta_ext * ty

        wx = rx - d_flat * ty
        wy = ry + d_flat * tx
        yaw = np.arctan2(ty, tx)
        return np.stack((wx, wy, yaw), axis=-1).reshape(s_arr.shape + (3,))
