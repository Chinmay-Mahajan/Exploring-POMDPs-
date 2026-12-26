"""Procedural MJCF XML generator for Phase 2: 2-Car (Red & Blue) Closed Race Course.

Circuit Design ("grand_prix")
-----------------------------
A closed ~78 m circuit (~5.0 m wide, plenty of room for two 0.6 m-wide cars to
race side-by-side and overtake) featuring:
    1. Long South Fast Lane (Start/Finish straight) -> full-throttle acceleration
    2. Sweeping East Corner -> high-speed curved apex
    3. North Technical S-Bend Chicane -> braking & rapid left-right-left transitions
    4. West Sweeping Bend -> fast exit back onto the Start/Finish straight

Barrier Walls
-------------
Generated cleanly by offsetting the closed centerline polygon inward and outward
by ``track_half_width = 2.5 m`` using mitered vertex normals, then sealing each
segment with slight longitudinal overlap so there are zero gaps.

Two Vehicles (Shared Architecture, Distinct Visuals)
----------------------------------------------------
- ``car0`` (**Red**):  body/joint/geom/actuator/site prefix ``car0_``
- ``car1`` (**Blue**): body/joint/geom/actuator/site prefix ``car1_``

Both cars use identical physical dimensions, rear-wheel velocity drive, front
steering position servos, and front-bumper +/-60 deg rangefinder sites.
Note: Per-ray hit-type flags (wall vs. opponent car) are computed in
``race_env.py`` using ``mujoco.mj_ray`` from each car's ``ray_site`` frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class SplitIsland:
    """Symmetric center barrier island creating two equal-difficulty branches.

    Placed along a straight centerline span from ``p_start`` to ``p_end``.
    Because the island is mirror-symmetric across the straight centerline,
    the Left and Right branches have identical path length, width, and curvature.
    """

    name: str
    p_start: Tuple[float, float]
    p_end: Tuple[float, float]
    max_half_width: float = 2.4
    taper_len: float = 5.5
    wall_thickness: float = 0.34
    wall_height: float = 0.92


@dataclass(frozen=True)
class RaceTrackConfig:
    """Geometric definition of a closed-loop race circuit.

    Attributes:
        name: Track preset name.
        waypoints: Ordered CCW closed-loop centerline vertices ``(x, y)`` in meters.
        track_half_width: Default half-width of drivable asphalt (full width = 2x).
        vertex_half_widths: Optional per-vertex half-widths (len == len(waypoints))
            allowing roads to widen on overtaking straights, flare around split
            islands, and narrow into tight braking bottlenecks.
        split_islands: Optional tuple of symmetric center islands creating
            equal-difficulty branching paths.
        wall_thickness: Barrier thickness (meters).
        wall_height: Barrier height (meters).
        target_laps: Default laps to win 1st place.
    """

    name: str
    waypoints: Tuple[Tuple[float, float], ...]
    track_half_width: float = 2.5
    vertex_half_widths: Tuple[float, ...] | None = None
    split_islands: Tuple[SplitIsland, ...] = ()
    wall_thickness: float = 0.32
    wall_height: float = 0.85
    target_laps: int = 1


# ---------------------------------------------------------------------------
# Closed-Loop Race Course Presets (CCW order, starting on the South Fast Lane)
# ---------------------------------------------------------------------------
# Smoothly subdivided polygon vertices around a ~78 m Grand Prix circuit:
#   - South Fast Lane:  (-11, -7.8) -> (+11, -7.8)   [22 m straight!]
#   - East Sweeper:     curves up around (+15.5, 0) -> (+10.5, +6.2)
#   - North Chicane:    (+10.5, +6.2) -> (+5.0, +7.6) -> (+0.5, +4.2) -> (-4.5, +7.6) -> (-10.5, +6.6)
#   - West Sweeper:     curves down around (-15.0, 0) -> (-11.0, -7.8)
RACE_TRACK_PRESETS = {
    "grand_prix": RaceTrackConfig(
        name="grand_prix",
        waypoints=(
            (-10.5, -7.8),
            (-3.0, -7.8),
            (4.5, -7.8),
            (11.0, -7.8),
            (14.5, -6.2),
            (15.8, -2.5),
            (15.2, 2.0),
            (13.0, 5.4),
            (9.2, 7.2),
            (4.8, 7.2),
            (0.6, 4.4),
            (-3.8, 7.4),
            (-9.2, 7.2),
            (-13.4, 5.2),
            (-15.2, 1.4),
            (-15.0, -3.2),
            (-13.5, -6.4),
        ),
        track_half_width=2.5,
        wall_thickness=0.32,
        wall_height=0.85,
        target_laps=1,
    ),
    # Simpler high-speed oval with gentle turns (great for quick warm-up / testing)
    "oval": RaceTrackConfig(
        name="oval",
        waypoints=(
            (-10.0, -6.5),
            (0.0, -6.5),
            (10.0, -6.5),
            (13.8, -4.5),
            (15.2, 0.0),
            (13.8, 4.5),
            (10.0, 6.5),
            (0.0, 6.5),
            (-10.0, 6.5),
            (-13.8, 4.5),
            (-15.2, 0.0),
            (-13.8, -4.5),
        ),
        track_half_width=2.6,
        wall_thickness=0.32,
        wall_height=0.85,
        target_laps=1,
    ),
    # Large overtaking circuit (~205 m lap, 7.6 m wide open lanes!):
    #   - 60 m South Main Overtaking Straight  (-30, -15) -> (+30, -15)
    #   - High-speed East Sweeping Hairpin     (+30, -15) -> (+40, -3) -> (+22, +16)
    #   - 50 m North Back Overtaking Straight  (+22, +16) -> (-28, +16)
    #   - Flowing West S-Bend / Double Curve   (-28, +16) -> (-39, +5) -> (-34, -2) -> (-39, -9) -> (-30, -15)
    "mega_circuit": RaceTrackConfig(
        name="mega_circuit",
        waypoints=(
            (-30.0, -15.0),
            (-15.0, -15.0),
            (0.0, -15.0),
            (15.0, -15.0),
            (30.0, -15.0),
            (37.0, -11.5),
            (40.0, -4.0),
            (39.0, 4.5),
            (33.5, 11.5),
            (25.0, 15.8),
            (10.0, 16.0),
            (-8.0, 16.0),
            (-26.0, 16.0),
            (-34.5, 12.8),
            (-39.0, 6.0),
            (-35.0, -1.5),
            (-39.0, -8.5),
            (-36.5, -13.2),
        ),
        track_half_width=3.8,
        wall_thickness=0.38,
        wall_height=0.92,
        target_laps=1,
    ),
    # Broad multi-branch Grand Complex (~315 m lap, variable width 4.0 m -> 13.4 m):
    #   1. South Main Overtaking Straight (56 m, WIDE 8.8 m) : (-28,-28) -> (+28,-28)
    #   2. SE Sweeper -> East Branching Fork #1 (36 m straight, FLARED 12.8 m,
    #      symmetric 24 m center island -> twin equal-difficulty 3.8 m paths!)
    #   3. NE Tight Braking Chicane (NARROW 4.0 m) : prompts hard braking & speed control
    #   4. North Branching Back Straight (52 m, FLARED 13.4 m,
    #      symmetric 30 m center island -> twin equal-difficulty 3.9 m paths!)
    #   5. NW Fast Entry -> West Narrow S-Bend Bottleneck (NARROW 4.0 m tight turns)
    "split_circuit": RaceTrackConfig(
        name="split_circuit",
        waypoints=(
            # Sector 1: South Main Overtaking Straight (wide 8.8 m)
            (-28.0, -28.0),   # 0: Start/Finish straight entry
            (-14.0, -28.0),   # 1
            (0.0, -28.0),     # 2
            (14.0, -28.0),    # 3
            (28.0, -28.0),    # 4: End of South straight
            # SE Sweeper transitioning smoothly into East Branching Straight
            (39.0, -25.0),    # 5
            (46.0, -18.0),    # 6: Straight entry
            # Sector 2: East Equal-Difficulty Branching Fork #1 (flares smoothly to 12.8 m)
            (46.0, -13.0),    # 7: Island 1 entry taper
            (46.0, -6.0),     # 8: Island 1 full width
            (46.0, 6.0),      # 9: Island 1 full width
            (46.0, 13.0),     # 10: Island 1 exit taper
            (46.0, 18.0),     # 11: Merge & funnel into NE narrow chicane
            # Sector 3: NE Narrow Tight Chicane (4.0 m wide -> braking & speed control!)
            (41.5, 25.0),     # 12
            (33.5, 28.0),     # 13: Narrow entry
            (26.0, 23.0),     # 14: Tight inward apex
            (18.0, 28.0),     # 15: Chicane exit opening up
            # Sector 4: North Equal-Difficulty Branching Fork #2 (flares smoothly to 13.4 m)
            (11.0, 28.0),     # 16: Island 2 entry taper
            (3.0, 28.0),      # 17: Island 2 full width
            (-13.0, 28.0),    # 18: Island 2 full width
            (-21.0, 28.0),    # 19: Island 2 exit taper
            (-32.0, 28.0),    # 20: Wide overtaking exit
            # Sector 5: NW Sweeper -> West Narrow Technical S-Bend (4.0 m wide!)
            (-42.5, 24.5),    # 21: Fast sweeper
            (-48.0, 15.0),    # 22: Funnel into West narrow bottleneck
            (-48.0, 6.0),     # 23: Narrow entry
            (-41.5, -1.5),    # 24: Tight right-hand apex
            (-48.0, -9.5),    # 25: Tight left-hand apex
            (-45.5, -19.5),   # 26: Exit widening back out
            (-38.5, -26.0),   # 27: Slingshot onto South Main Straight
        ),
        track_half_width=4.4,
        vertex_half_widths=(
            # Sector 1: South Main Straight (8.8 m wide)
            4.4, 4.4, 4.4, 4.4, 4.4,
            # SE Sweeper
            4.0, 4.4,
            # Sector 2: East Split Fork #1 (smooth flare 4.4 -> 5.4 -> 6.4 -> 5.4 -> 4.2)
            5.4, 6.4, 6.4, 5.4, 4.0,
            # Sector 3: NE Tight Braking Chicane (narrows smoothly to 4.0 m!)
            2.6, 2.0, 2.0, 2.6,
            # Sector 4: North Split Fork #2 (smooth flare 2.6 -> 5.6 -> 6.7 -> 5.6 -> 4.4)
            5.6, 6.7, 6.7, 5.6, 4.4,
            # Sector 5: NW Sweeper -> West Narrow S-Bend Bottleneck (narrows to 4.0 m!)
            3.6, 2.6, 2.0, 2.0, 2.0, 2.8, 3.8,
        ),
        split_islands=(
            SplitIsland(
                name="east_fork",
                p_start=(46.0, -11.5),
                p_end=(46.0, 11.5),
                max_half_width=2.3,
                taper_len=5.5,
            ),
            SplitIsland(
                name="north_fork",
                p_start=(9.5, 28.0),
                p_end=(-19.5, 28.0),
                max_half_width=2.5,
                taper_len=6.0,
            ),
        ),
        wall_thickness=0.36,
        wall_height=0.92,
        target_laps=1,
    ),
}


def get_race_track_config(name: str = "grand_prix") -> RaceTrackConfig:
    """Look up a built-in ``RaceTrackConfig`` by name."""
    if name not in RACE_TRACK_PRESETS:
        avail = ", ".join(sorted(RACE_TRACK_PRESETS.keys()))
        raise ValueError(f"Unknown race track '{name}'. Available: {avail}")
    return RACE_TRACK_PRESETS[name]


class TrackGeometry:
    """Precomputed closed-loop centerline geometry for fast progress & lookahead queries.

    Every point on the track has a continuous arc-length coordinate ``s in [0, total_length)``.
    """

    def __init__(self, config: RaceTrackConfig) -> None:
        self.config = config
        self.pts = np.asarray(config.waypoints, dtype=np.float64)  # [M, 2]
        self.n_pts = len(self.pts)

        # Segment vectors P_i -> P_{(i+1) % M}
        next_pts = np.roll(self.pts, -1, axis=0)
        self.seg_vecs = next_pts - self.pts  # [M, 2]
        self.seg_lens = np.linalg.norm(self.seg_vecs, axis=1)  # [M]
        self.seg_dirs = self.seg_vecs / np.maximum(self.seg_lens[:, None], 1e-9)

        # Cumulative arc-length at each vertex
        self.cum_s = np.zeros(self.n_pts, dtype=np.float64)
        self.cum_s[1:] = np.cumsum(self.seg_lens[:-1])
        self.total_length = float(np.sum(self.seg_lens))

        # Per-vertex half-widths (constant fallback for uniform-width circuits)
        if config.vertex_half_widths is not None:
            if len(config.vertex_half_widths) != self.n_pts:
                raise ValueError(
                    f"vertex_half_widths length ({len(config.vertex_half_widths)}) "
                    f"must match waypoints ({self.n_pts})"
                )
            self.vertex_hw = np.asarray(config.vertex_half_widths, dtype=np.float64)
        else:
            self.vertex_hw = np.full(self.n_pts, float(config.track_half_width), dtype=np.float64)

        # Compute mitered left (inner for CCW) and right (outer for CCW) boundary loops
        self.left_loop, self.right_loop = self._compute_boundary_loops(self.vertex_hw)

        # Precompute split-island polygons & arc-length intervals for branch-aware lookahead
        self.island_infos: List[dict] = []
        for isl in config.split_islands:
            p0 = np.asarray(isl.p_start, dtype=np.float64)
            p1 = np.asarray(isl.p_end, dtype=np.float64)
            vec = p1 - p0
            length = float(np.linalg.norm(vec))
            t_vec = vec / max(length, 1e-9)
            n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
            taper = min(float(isl.taper_len), 0.45 * length)
            hw = float(isl.max_half_width)
            # Symmetric 6-vertex diamond/hexagon polygon (CCW order)
            poly = np.array(
                [
                    p0,
                    p0 + taper * t_vec - hw * n_vec,
                    p1 - taper * t_vec - hw * n_vec,
                    p1,
                    p1 - taper * t_vec + hw * n_vec,
                    p0 + taper * t_vec + hw * n_vec,
                ],
                dtype=np.float64,
            )
            s_start, _, _ = self.project(float(p0[0]), float(p0[1]))
            s_end, _, _ = self.project(float(p1[0]), float(p1[1]))
            self.island_infos.append(
                {
                    "config": isl,
                    "poly": poly,
                    "s_start": s_start,
                    "s_end": s_end,
                    "length": length,
                    "taper": taper,
                    "max_hw": hw,
                }
            )

    def _compute_boundary_loops(
        self, vertex_hw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute clean miter-offset left (+normal) and right (-normal) wall vertices."""
        left_pts = np.zeros_like(self.pts)
        right_pts = np.zeros_like(self.pts)

        for i in range(self.n_pts):
            t_prev = self.seg_dirs[(i - 1) % self.n_pts]
            t_curr = self.seg_dirs[i]
            # Left normals (CCW -> inward)
            n_prev = np.array([-t_prev[1], t_prev[0]])
            n_curr = np.array([-t_curr[1], t_curr[0]])
            miter = n_prev + n_curr
            norm_m = float(np.linalg.norm(miter))
            if norm_m < 1e-6:
                miter = n_curr
                scale = 1.0
            else:
                miter = miter / norm_m
                denom = max(0.55, float(np.dot(miter, n_curr)))
                scale = 1.0 / denom
            offset = float(vertex_hw[i]) * scale * miter
            left_pts[i] = self.pts[i] + offset
            right_pts[i] = self.pts[i] - offset

        return left_pts, right_pts

    def half_width_at_s(self, s: float) -> float:
        """Linearly interpolate road half-width at wrapped arc-length ``s``."""
        s_wrap = float(s) % self.total_length
        idx = int(np.searchsorted(self.cum_s, s_wrap, side="right")) - 1
        idx = max(0, min(self.n_pts - 1, idx))
        nxt = (idx + 1) % self.n_pts
        frac = (s_wrap - self.cum_s[idx]) / max(float(self.seg_lens[idx]), 1e-9)
        frac = float(np.clip(frac, 0.0, 1.0))
        return float((1.0 - frac) * self.vertex_hw[idx] + frac * self.vertex_hw[nxt])

    def island_half_width_at_s(self, s: float, pad_m: float = 0.0) -> float:
        """Return center-island half-width at ``s`` (``0.0`` outside split zones)."""
        if not self.island_infos:
            return 0.0
        s_wrap = float(s) % self.total_length
        L = self.total_length
        for info in self.island_infos:
            ds = (s_wrap - info["s_start"]) % L
            span = info["length"]
            if -pad_m <= ds <= span + pad_m:
                if ds <= 0.0 or ds >= span:
                    return 0.05 if pad_m > 0.0 else 0.0
                taper = info["taper"]
                hw = info["max_hw"]
                if ds < taper:
                    return float(hw * (ds / max(taper, 1e-6)))
                if ds > span - taper:
                    return float(hw * ((span - ds) / max(taper, 1e-6)))
                return float(hw)
        return 0.0

    def lookahead_point(
        self, x: float, y: float, s: float, dist: float
    ) -> Tuple[float, float]:
        """Branch-aware lookahead target ``dist`` meters ahead along the circuit.

        On standard tracks (no split islands), identical to ``point_at_s(s + dist)``.
        Inside or approaching a symmetric split island, smoothly guides the car
        down the centerline of whichever branch (Left or Right) it favors, never
        pointing directly into the divider barrier.
        """
        s_target = (float(s) + float(dist)) % self.total_length
        tx, ty, thdg = self.point_at_s(s_target)
        if not self.island_infos:
            return tx, ty

        ihw = self.island_half_width_at_s(s_target, pad_m=1.5)
        if ihw <= 0.0:
            return tx, ty

        # Car's current lateral side relative to centerline determines chosen branch
        _, lat_curr, _ = self.project(x, y)
        side = 1.0 if lat_curr >= 0.0 else -1.0
        road_hw = self.half_width_at_s(s_target)
        # Branch centerline sits halfway between island wall and outer track wall
        branch_lat = side * 0.5 * (ihw + road_hw)
        nx, ny = -math.sin(thdg), math.cos(thdg)
        return float(tx + branch_lat * nx), float(ty + branch_lat * ny)

    def project(self, x: float, y: float) -> Tuple[float, float, float]:
        """Project world ``(x, y)`` onto the closest point on the centerline.

        Returns:
            ``(s, lateral_offset, heading_rad)`` where:
                - ``s`` is arc-length in ``[0, total_length)``
                - ``lateral_offset`` is signed distance from centerline (+ = left)
                - ``heading_rad`` is centerline tangent angle at the projection
        """
        p = np.array([x, y], dtype=np.float64)
        rel = p[None, :] - self.pts  # [M, 2]
        # Parametric projection t in [0, 1] along each segment
        t = np.sum(rel * self.seg_dirs, axis=1) / np.maximum(self.seg_lens, 1e-9)
        t_clamped = np.clip(t, 0.0, 1.0)
        closest = self.pts + (t_clamped * self.seg_lens)[:, None] * self.seg_dirs
        dists_sq = np.sum((p[None, :] - closest) ** 2, axis=1)
        idx = int(np.argmin(dists_sq))

        s = float(self.cum_s[idx] + t_clamped[idx] * self.seg_lens[idx]) % self.total_length
        diff = p - closest[idx]
        left_n = np.array([-self.seg_dirs[idx, 1], self.seg_dirs[idx, 0]])
        lat = float(np.dot(diff, left_n))
        heading = math.atan2(float(self.seg_dirs[idx, 1]), float(self.seg_dirs[idx, 0]))
        return s, lat, heading

    def point_at_s(self, s: float) -> Tuple[float, float, float]:
        """Return centerline ``(x, y, heading_rad)`` at wrapped arc-length ``s``."""
        s_wrap = float(s) % self.total_length
        idx = int(np.searchsorted(self.cum_s, s_wrap, side="right")) - 1
        idx = max(0, min(self.n_pts - 1, idx))
        ds = s_wrap - self.cum_s[idx]
        pt = self.pts[idx] + ds * self.seg_dirs[idx]
        heading = math.atan2(float(self.seg_dirs[idx, 1]), float(self.seg_dirs[idx, 0]))
        return float(pt[0]), float(pt[1]), heading


def _yaw_to_quat(yaw_rad: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _wall_segments_xml(
    loop_pts: np.ndarray,
    prefix: str,
    thickness: float,
    height: float,
    rgba_even: str,
    rgba_odd: str,
) -> List[str]:
    """Generate alternating curb-colored box geoms sealing a closed barrier loop."""
    lines: List[str] = []
    n = len(loop_pts)
    half_t = 0.5 * thickness
    half_h = 0.5 * height
    for i in range(n):
        p0 = loop_pts[i]
        p1 = loop_pts[(i + 1) % n]
        mid = 0.5 * (p0 + p1)
        dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        seg_len = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        qw, qx, qy, qz = _yaw_to_quat(yaw)
        rgba = rgba_even if (i % 2 == 0) else rgba_odd
        # Slight +0.12 m longitudinal overlap guarantees seamless barrier joints
        half_len = 0.5 * seg_len + 0.08
        lines.append(
            f'    <geom name="{prefix}_{i}" type="box" '
            f'pos="{mid[0]:.3f} {mid[1]:.3f} {half_h:.3f}" '
            f'quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}" '
            f'size="{half_len:.3f} {half_t:.3f} {half_h:.3f}" '
            f'rgba="{rgba}" friction="0.7 0.005 0.0001"/>'
        )
    return lines


# Side blind-spot / flank ray angles (degrees relative to chassis +X):
#   Right flank (-Y): -105 deg (rear-quarter), -90 deg (direct right), -75 deg (front-quarter)
#   Left flank  (+Y):  +75 deg (front-quarter), +90 deg (direct left), +105 deg (rear-quarter)
DEFAULT_SIDE_RAY_ANGLES_DEG: Tuple[float, ...] = (-105.0, -90.0, -75.0, 75.0, 90.0, 105.0)


def _car_body_xml(
    prefix: str,
    pos_xy: Tuple[float, float],
    yaw_rad: float,
    body_rgba: str,
    cabin_rgba: str,
    stripe_rgba: str,
    n_rays: int,
    fov_deg: float,
    side_ray_angles_deg: Tuple[float, ...] = DEFAULT_SIDE_RAY_ANGLES_DEG,
    torque_control: bool = True,
    chassis_start_z: float = 0.16,
) -> Tuple[str, List[str], List[str]]:
    """Build MJCF body XML, self-contact exclusions, and actuators for one car."""
    sx, sy = pos_xy
    qw, qx, qy, qz = _yaw_to_quat(yaw_rad)
    wheel_quat = "0.7071068 0.7071068 0 0"

    half_fov_rad = math.radians(0.5 * fov_deg)
    if n_rays == 1:
        ray_angles = [0.0]
    else:
        ray_angles = [
            -half_fov_rad + i * (2.0 * half_fov_rad) / (n_rays - 1)
            for i in range(n_rays)
        ]

    # Front +/-60 deg cone mounted at front bumper (x = +0.46)
    ray_site_lines = [
        (
            f'      <site name="{prefix}_ray_site_{idx}" pos="0.46 0.0 0.04" '
            f'zaxis="{math.cos(a):.6f} {math.sin(a):.6f} 0.0" '
            f'size="0.012" rgba="1.0 0.9 0.2 0.75"/>'
        )
        for idx, a in enumerate(ray_angles)
    ]

    # Side flank sensors mounted at mid-door (x = 0.0, y = +/-0.26, z = +0.06).
    # Local z = +0.06 (world z = 0.22 m) sits 2 cm ABOVE all four wheels (top at
    # local z = +0.04) so side rays never hit own wheels even at full steering lock,
    # while cleanly intersecting rival chassis (world z in [0.07, 0.25]) and walls.
    for s_idx, deg in enumerate(side_ray_angles_deg):
        rad = math.radians(deg)
        side_y = 0.26 if deg > 0.0 else -0.26
        ray_site_lines.append(
            f'      <site name="{prefix}_ray_site_{n_rays + s_idx}" pos="0.0 {side_y:+.2f} 0.06" '
            f'zaxis="{math.cos(rad):.6f} {math.sin(rad):.6f} 0.0" '
            f'size="0.012" rgba="0.2 0.95 1.0 0.85"/>'
        )
    # Torque control (<motor>) does not need heavy velocity-servo armature/damping;
    # lighter rotor armature (0.015) and rolling damping (0.01) give realistic 0.5-0.6g
    # acceleration, smooth coasting, and clean braking while staying RK4-stable.
    spin_damp = "0.01" if torque_control else "0.05"
    front_arm = "0.01" if torque_control else "0.02"
    rear_arm = "0.015" if torque_control else "0.08"

    ray_sites_xml = "\n".join(ray_site_lines)

    body_xml = f"""    <body name="{prefix}_chassis" pos="{sx:.3f} {sy:.3f} {chassis_start_z:.3f}"
          quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">
      <freejoint name="{prefix}_free"/>

      <geom name="{prefix}_chassis_geom" type="box" size="0.45 0.24 0.09"
            mass="12.0" rgba="{body_rgba}" friction="0.5 0.005 0.0001"/>

      <!-- Visual cabin & front racing stripe (sites: zero mass, zero collision, ray-transparent) -->
      <site name="{prefix}_cabin" type="box" pos="-0.06 0.0 0.11" size="0.20 0.18 0.045"
            rgba="{cabin_rgba}"/>
      <site name="{prefix}_nose_stripe" type="box" pos="0.34 0.0 0.095" size="0.08 0.18 0.01"
            rgba="{stripe_rgba}"/>

      <!-- Front-facing F1 T-cam egocentric RGB camera (looks along +X, pitched 14 deg down) -->
      <camera name="{prefix}_ego_cam" pos="0.22 0.0 0.52"
              xyaxes="0 -1 0 0.241922 0 0.970296" fovy="75"/>
      <!-- Left & Right flank cameras (+68 / -68 deg yaw, 14 deg down, fovy=100 for seamless 198 deg pano) -->
      <camera name="{prefix}_left_cam" pos="0.10 0.22 0.46"
              xyaxes="0.927184 -0.374607 0 0.090626 0.224306 0.970296" fovy="100"/>
      <camera name="{prefix}_right_cam" pos="0.10 -0.22 0.46"
              xyaxes="-0.927184 -0.374607 0 0.090626 -0.224306 0.970296" fovy="100"/>

      <!-- Front-facing +/-60 deg rangefinder sites -->
{ray_sites_xml}

      <!-- Front-Left Steering Knuckle + Wheel -->
      <body name="{prefix}_fl_knuckle" pos="0.32 0.29 -0.06">
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.005 0.005 0.005"/>
        <joint name="{prefix}_fl_steer_j" type="hinge" axis="0 0 1"
               limited="true" range="-0.6 0.6" damping="2.0" armature="0.05"/>
        <body name="{prefix}_fl_wheel" pos="0 0 0">
          <joint name="{prefix}_fl_spin" type="hinge" axis="0 1 0" damping="{spin_damp}" armature="{front_arm}"/>
          <geom name="{prefix}_fl_wheel_geom" type="cylinder" size="0.10 0.038"
                quat="{wheel_quat}" mass="0.8"
                friction="1.25 0.005 0.0001" rgba="0.14 0.15 0.17 1.0"/>
        </body>
      </body>

      <!-- Front-Right Steering Knuckle + Wheel -->
      <body name="{prefix}_fr_knuckle" pos="0.32 -0.29 -0.06">
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.005 0.005 0.005"/>
        <joint name="{prefix}_fr_steer_j" type="hinge" axis="0 0 1"
               limited="true" range="-0.6 0.6" damping="2.0" armature="0.05"/>
        <body name="{prefix}_fr_wheel" pos="0 0 0">
          <joint name="{prefix}_fr_spin" type="hinge" axis="0 1 0" damping="{spin_damp}" armature="{front_arm}"/>
          <geom name="{prefix}_fr_wheel_geom" type="cylinder" size="0.10 0.038"
                quat="{wheel_quat}" mass="0.8"
                friction="1.25 0.005 0.0001" rgba="0.14 0.15 0.17 1.0"/>
        </body>
      </body>

      <!-- Rear-Left Driven Wheel -->
      <body name="{prefix}_rl_wheel" pos="-0.32 0.29 -0.06">
        <joint name="{prefix}_rl_spin" type="hinge" axis="0 1 0" damping="{spin_damp}" armature="{rear_arm}"/>
        <geom name="{prefix}_rl_wheel_geom" type="cylinder" size="0.10 0.042"
              quat="{wheel_quat}" mass="1.0"
              friction="1.35 0.005 0.0001" rgba="0.12 0.13 0.15 1.0"/>
      </body>

      <!-- Rear-Right Driven Wheel -->
      <body name="{prefix}_rr_wheel" pos="-0.32 -0.29 -0.06">
        <joint name="{prefix}_rr_spin" type="hinge" axis="0 1 0" damping="{spin_damp}" armature="{rear_arm}"/>
        <geom name="{prefix}_rr_wheel_geom" type="cylinder" size="0.10 0.042"
              quat="{wheel_quat}" mass="1.0"
              friction="1.35 0.005 0.0001" rgba="0.12 0.13 0.15 1.0"/>
      </body>
    </body>"""

    excludes = [
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_fl_knuckle"/>',
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_fr_knuckle"/>',
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_fl_wheel"/>',
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_fr_wheel"/>',
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_rl_wheel"/>',
        f'    <exclude body1="{prefix}_chassis" body2="{prefix}_rr_wheel"/>',
    ]

    if torque_control:
        # True gas/brake pedal torque control (<motor>): action in [-1, 1] directly
        # applies +/-6.5 N*m per rear wheel; throttle=0 coasts on momentum!
        drive_actuators = [
            f'    <motor name="{prefix}_rl_drive" joint="{prefix}_rl_spin" gear="6.5" ctrlrange="-1 1"/>',
            f'    <motor name="{prefix}_rr_drive" joint="{prefix}_rr_spin" gear="6.5" ctrlrange="-1 1"/>',
        ]
    else:
        drive_actuators = [
            f'    <velocity name="{prefix}_rl_drive" joint="{prefix}_rl_spin" kv="4.0" ctrlrange="-40 40" forcerange="-9 9"/>',
            f'    <velocity name="{prefix}_rr_drive" joint="{prefix}_rr_spin" kv="4.0" ctrlrange="-40 40" forcerange="-9 9"/>',
        ]

    actuators = drive_actuators + [
        f'    <position name="{prefix}_fl_steer" joint="{prefix}_fl_steer_j" kp="25.0" ctrlrange="-0.6 0.6"/>',
        f'    <position name="{prefix}_fr_steer" joint="{prefix}_fr_steer_j" kp="25.0" ctrlrange="-0.6 0.6"/>',
    ]

    return body_xml, excludes, actuators


# Distinct racing liveries cycled for N-car grids: (name, body_rgba, cabin_rgba, stripe_rgba)
CAR_LIVERIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("RED",    "0.88 0.16 0.14 1.0", "0.32 0.08 0.08 0.95", "1.00 0.92 0.25 1.0"),
    ("BLUE",   "0.12 0.44 0.92 1.0", "0.08 0.18 0.36 0.95", "0.25 0.95 0.98 1.0"),
    ("GREEN",  "0.12 0.76 0.28 1.0", "0.06 0.28 0.12 0.95", "0.95 0.98 0.30 1.0"),
    ("YELLOW", "0.95 0.76 0.10 1.0", "0.36 0.28 0.05 0.95", "0.15 0.15 0.18 1.0"),
    ("PURPLE", "0.66 0.22 0.88 1.0", "0.24 0.08 0.34 0.95", "0.95 0.85 1.00 1.0"),
    ("ORANGE", "0.96 0.46 0.10 1.0", "0.36 0.18 0.05 0.95", "1.00 0.96 0.80 1.0"),
    ("CYAN",   "0.10 0.80 0.86 1.0", "0.05 0.28 0.32 0.95", "0.98 0.98 0.98 1.0"),
    ("PINK",   "0.94 0.28 0.62 1.0", "0.34 0.10 0.22 0.95", "1.00 0.92 0.96 1.0"),
)


def get_car_names(num_cars: int) -> Tuple[str, ...]:
    """Return human-readable car names for ``num_cars`` racers."""
    names: List[str] = []
    for i in range(num_cars):
        base = CAR_LIVERIES[i % len(CAR_LIVERIES)][0]
        names.append(base if i < len(CAR_LIVERIES) else f"{base}{i // len(CAR_LIVERIES) + 1}")
    return tuple(names)


def build_race_mjcf_xml(
    track: RaceTrackConfig | None = None,
    n_rays: int = 15,
    fov_deg: float = 120.0,
    side_ray_angles_deg: Tuple[float, ...] = DEFAULT_SIDE_RAY_ANGLES_DEG,
    torque_control: bool = True,
    num_cars: int = 2,
) -> Tuple[str, TrackGeometry]:
    """Procedurally generate an N-car closed race course MJCF XML.

    Args:
        track: Closed-loop track preset (default ``grand_prix``; also ``oval``, ``mega_circuit``).
        n_rays: Number of forward +/-60 deg rangefinder rays per car.
        fov_deg: Total forward FOV in degrees.
        side_ray_angles_deg: Side flank ray angles in degrees.
        torque_control: Use ``<motor>`` torque actuators if True, else ``<velocity>`` servos.
        num_cars: Number of racing cars spawned on the 2-wide F1 starting grid (>= 2).

    Returns:
        ``(xml_string, track_geometry)``
    """
    if num_cars < 2:
        raise ValueError(f"num_cars must be >= 2 for multi-car racing, got {num_cars}")
    if track is None:
        track = RACE_TRACK_PRESETS["grand_prix"]

    geom = TrackGeometry(track)

    # Inner (left) and outer (right) barrier walls with racing curb colors
    inner_walls = _wall_segments_xml(
        geom.left_loop,
        prefix="wall_inner",
        thickness=track.wall_thickness,
        height=track.wall_height,
        rgba_even="0.82 0.24 0.20 1.0",
        rgba_odd="0.92 0.92 0.94 1.0",
    )
    outer_walls = _wall_segments_xml(
        geom.right_loop,
        prefix="wall_outer",
        thickness=track.wall_thickness,
        height=track.wall_height,
        rgba_even="0.22 0.26 0.34 1.0",
        rgba_odd="0.34 0.38 0.46 1.0",
    )

    # Optional center divider islands (prefix "wall_island_" -> auto-detected by collision & rays!)
    island_walls: List[str] = []
    for isl_idx, isl_info in enumerate(geom.island_infos):
        isl_cfg: SplitIsland = isl_info["config"]
        island_walls.extend(
            _wall_segments_xml(
                isl_info["poly"],
                prefix=f"wall_island_{isl_idx}",
                thickness=isl_cfg.wall_thickness,
                height=isl_cfg.wall_height,
                rgba_even="0.94 0.62 0.12 1.0",
                rgba_odd="0.96 0.96 0.98 1.0",
            )
        )

    # Visual-only asphalt centerline & start/finish line (<site> so ray-transparent & non-colliding!)
    fx, fy, f_yaw = geom.point_at_s(0.0)
    f_qw, f_qx, f_qy, f_qz = _yaw_to_quat(f_yaw)
    finish_hw = geom.half_width_at_s(0.0)
    finish_line_xml = (
        f'    <site name="finish_line" type="box" '
        f'pos="{fx:.3f} {fy:.3f} 0.004" '
        f'quat="{f_qw:.6f} {f_qx:.6f} {f_qy:.6f} {f_qz:.6f}" '
        f'size="0.32 {finish_hw - 0.15:.3f} 0.004" '
        f'rgba="0.10 0.90 0.30 0.80"/>'
    )

    # Subtle centerline guide dashes (splits cleanly into twin branch dashes around islands!)
    dash_lines: List[str] = []
    n_dashes = int(geom.total_length // 3.5)
    for k in range(1, n_dashes):
        s_d = k * 3.5
        dx, dy, dyaw = geom.point_at_s(s_d)
        dqw, dqx, dqy, dqz = _yaw_to_quat(dyaw)
        ihw = geom.island_half_width_at_s(s_d, pad_m=1.0)
        if ihw > 0.0:
            road_hw = geom.half_width_at_s(s_d)
            branch_lat = 0.5 * (ihw + road_hw)
            nx, ny = -math.sin(dyaw), math.cos(dyaw)
            for tag, sgn in (("L", 1.0), ("R", -1.0)):
                bx, by = dx + sgn * branch_lat * nx, dy + sgn * branch_lat * ny
                dash_lines.append(
                    f'    <site name="lane_dash_{k}_{tag}" type="box" '
                    f'pos="{bx:.3f} {by:.3f} 0.003" '
                    f'quat="{dqw:.6f} {dqx:.6f} {dqy:.6f} {dqz:.6f}" '
                    f'size="0.65 0.06 0.003" rgba="0.98 0.88 0.25 0.55"/>'
                )
        else:
            dash_lines.append(
                f'    <site name="lane_dash_{k}" type="box" '
                f'pos="{dx:.3f} {dy:.3f} 0.003" '
                f'quat="{dqw:.6f} {dqx:.6f} {dqy:.6f} {dqz:.6f}" '
                f'size="0.65 0.06 0.003" rgba="0.95 0.95 0.95 0.45"/>'
            )

    # Generate N cars arranged on a 2-wide F1 starting grid along the South Fast Lane
    lat_offset = min(1.05, 0.38 * geom.half_width_at_s(1.8))
    row_spacing = 2.4
    car_bodies: List[str] = []
    all_excludes: List[str] = []
    all_actuators: List[str] = []

    for i in range(num_cars):
        row = i // 2
        col = i % 2
        s_grid = 1.8 + row * row_spacing
        gx, gy, gyaw = geom.point_at_s(s_grid)
        nx, ny = -math.sin(gyaw), math.cos(gyaw)
        side = 1.0 if col == 0 else -1.0
        pos_xy = (gx + side * lat_offset * nx, gy + side * lat_offset * ny)

        livery_name, body_rgba, cabin_rgba, stripe_rgba = CAR_LIVERIES[i % len(CAR_LIVERIES)]
        c_xml, c_excl, c_act = _car_body_xml(
            prefix=f"car{i}",
            pos_xy=pos_xy,
            yaw_rad=gyaw,
            body_rgba=body_rgba,
            cabin_rgba=cabin_rgba,
            stripe_rgba=stripe_rgba,
            n_rays=n_rays,
            fov_deg=fov_deg,
            side_ray_angles_deg=side_ray_angles_deg,
            torque_control=torque_control,
        )
        car_bodies.append(f"    <!-- Car {i}: {livery_name} -->\n{c_xml}")
        all_excludes.extend(c_excl)
        all_actuators.extend(c_act)

    walls_xml = "\n".join(inner_walls + outer_walls + island_walls)
    dashes_xml = "\n".join(dash_lines)
    cars_xml = "\n\n".join(car_bodies)
    excludes_xml = "\n".join(all_excludes)
    actuators_xml = "\n".join(all_actuators)

    # Dynamically size asphalt plane & far clip to fit arbitrarily large circuits
    all_pts = np.vstack([geom.left_loop, geom.right_loop])
    floor_hx = float(np.max(np.abs(all_pts[:, 0])) + 12.0)
    floor_hy = float(np.max(np.abs(all_pts[:, 1])) + 12.0)
    tex_rep_x = max(16, int(round(floor_hx * 0.8)))
    tex_rep_y = max(16, int(round(floor_hy * 0.8)))
    zfar = max(140.0, 3.5 * max(floor_hx, floor_hy))

    xml = f"""<mujoco model="pomdp_race_{track.name}">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>

  <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.45 0.45 0.48" diffuse="0.72 0.72 0.72" specular="0.2 0.2 0.2"/>
    <!-- znear is scaled by model.stat.extent in MuJoCo; 0.002 keeps near clip ~0.1m on large circuits -->
    <map znear="0.002" zfar="{zfar:.1f}"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.48 0.68 0.92" rgb2="0.20 0.28 0.42"
             width="256" height="256"/>
    <texture name="asphalt_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.30 0.32 0.35" rgb2="0.27 0.29 0.32"/>
    <material name="asphalt_mat" texture="asphalt_tex" texrepeat="{tex_rep_x} {tex_rep_y}" reflectance="0.06"/>
  </asset>

  <worldbody>
    <light name="sun" pos="0 0 38" dir="0 0 -1" directional="true"
           diffuse="0.88 0.88 0.88" specular="0.15 0.15 0.15"/>

    <!-- Track Surface -->
    <geom name="floor" type="plane" pos="0 0 0" size="{floor_hx:.1f} {floor_hy:.1f} 0.1"
          material="asphalt_mat" friction="1.15 0.005 0.0001"/>

    <!-- Start/Finish Line & Lane Dashes (ray-transparent sites) -->
{finish_line_xml}
{dashes_xml}

    <!-- Closed-Loop Inner & Outer Track Barriers -->
{walls_xml}

    <!-- Racing Grid ({num_cars} Cars) -->
{cars_xml}
  </worldbody>

  <contact>
{excludes_xml}
  </contact>

  <!-- Actuators: 4 per car (rl_drive, rr_drive, fl_steer, fr_steer) -->
  <actuator>
{actuators_xml}
  </actuator>
</mujoco>
"""
    return xml, geom
