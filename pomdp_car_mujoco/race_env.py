"""Phase 2 Multi-Car (N-Car) Closed-Loop Race Course POMDP Environment.

True Environment State (s_t) vs. Per-Car Agent Observation (o_t^(i))
--------------------------------------------------------------------
1. TRUE UNDERLYING STATE s_t (in MuJoCo ``MjData`` + track geometry):
   - ``qpos`` (13 * N dims): 3D position (x, y, z), quaternion, front steering
     hinge angles (fl_steer_j, fr_steer_j), and 4 wheel spin angles for all N cars.
   - ``qvel`` (12 * N dims): 3D linear velocity (forward speed + lateral slip),
     3D angular velocity (yaw rate), steering angular velocities, and wheel spin
     speeds for all N cars.
   - Full closed-loop track geometry and exact arc-length race progress of every car.

2. PER-CAR EGOCENTRIC OBSERVATION o_t^(i) in R^(2 * n_total_rays + 6) = R^48:
   (Dimension is invariant to N so the exact same GTrXL policy drives 2, 4, 6+ cars!)
   - ``[0 : n_rays]``          : 15 front rangefinders (+/-60 deg, range 8.0 m)
                                 + 6 side flank rangefinders (+/-75, +/-90, +/-105 deg,
                                 range 4.0 m), normalized to [0, 1] with Gaussian
                                 sensor noise (default sigma = 0.02).
   - ``[n_rays : 2*n_rays]``   : Per-ray hit-type flag (1.0 = ANY rival car,
                                 0.0 = wall / no hit).
   - ``[2*n_rays : +2]``       : sin/cos of egocentric bearing to near centerline
                                 lookahead (+5.0 m ahead along the track).
   - ``[2*n_rays+2 : +4]``     : sin/cos of egocentric bearing to far centerline
                                 lookahead (+11.5 m ahead to anticipate corners).
   - ``[2*n_rays+4]``          : Relative race gap to 1st (or 2nd if leading),
                                 clipped to [-1, 1].
   - ``[2*n_rays+5]``          : Normalized race completion clip(s_self/L_race, 0, 1).

   Intentionally OMITTED from o_t^(i): linear velocity, lateral slip, yaw rate,
   steering angles, wheel spin speeds, global (x, y), and rear blind zone.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .race_assets import (
    DEFAULT_SIDE_RAY_ANGLES_DEG,
    RaceTrackConfig,
    TrackGeometry,
    build_race_mjcf_xml,
    get_car_names,
    get_race_track_config,
)


CAR_NAMES = ("RED", "BLUE")


def _wrap_angle(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _quat_to_yaw(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = (
        float(quat_wxyz[0]),
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
    )
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class MuJoCoRacePOMDP:
    """N-Car Headless-Capable MuJoCo Race Course POMDP.

    Interface (vectorized across ``num_cars`` racers):
        - ``reset(seed=None)`` -> ``(obs [N, obs_dim], info)``
        - ``step(actions [N, 2])`` -> ``(obs [N, obs_dim], rewards [N], terminated [N], truncated [N], info)``
    """

    def __init__(
        self,
        track: str | RaceTrackConfig = "grand_prix",
        num_cars: int = 2,
        n_rays: int = 15,
        side_ray_angles_deg: Tuple[float, ...] = DEFAULT_SIDE_RAY_ANGLES_DEG,
        fov_deg: float = 120.0,
        ray_cutoff: float = 8.0,
        side_ray_cutoff: float = 4.0,
        frame_skip: int = 5,
        target_laps: int = 1,
        max_steps: int = 800,
        start_mode: str = "rolling",
        sensor_noise: bool = True,
        sensor_noise_std: float = 0.02,
        bearing_noise_std: float = 0.015,
        first_place_prize: float = 150.0,
        losing_penalty: float = 20.0,
        lead_reward: float = 0.08,
        trail_penalty: float = 0.0,
        overtake_bonus: float = 15.0,
        overtaken_penalty: float = 6.0,
        crash_penalty: float = 150.0,
        car_collision_penalty: float = 80.0,
        min_speed: float = 0.35,
        stall_penalty: float = 0.10,
        torque_control: bool = True,
        car_max_speeds: Optional[Sequence[float]] = None,
        speed_mean: Optional[float] = None,
        speed_std: float = 0.75,
        max_steer_rad: float = 0.6,
        tire_grip_scale: float = 1.0,
        motor_power_scale: float = 1.0,
        head_start_m: float = 0.0,
        continue_on_crash: bool = True,
        obs_mode: str = "raycast",
        image_size: int = 64,
        vision_pano: bool = False,
        action_repeat: int = 1,
        shared_renderer: Optional[mujoco.Renderer] = None,
        shared_side_renderer: Optional[mujoco.Renderer] = None,
    ) -> None:
        if num_cars < 2:
            raise ValueError(f"num_cars must be >= 2, got {num_cars}")

        self.track_config: RaceTrackConfig = (
            get_race_track_config(track) if isinstance(track, str) else track
        )
        self.num_cars = int(num_cars)
        self.car_names: Tuple[str, ...] = get_car_names(self.num_cars)
        self.car_prefixes: Tuple[str, ...] = tuple(f"car{i}" for i in range(self.num_cars))

        self.n_front_rays = int(n_rays)
        self.side_ray_angles_deg = tuple(float(a) for a in side_ray_angles_deg)
        self.n_side_rays = len(self.side_ray_angles_deg)
        # Total rays per car = front cone (15) + left/right side flank rays (6) = 21
        self.n_rays = self.n_front_rays + self.n_side_rays
        self.fov_deg = float(fov_deg)
        self.ray_cutoff = float(ray_cutoff)
        self.side_ray_cutoff = float(side_ray_cutoff)
        self.ray_cutoffs = np.array(
            [self.ray_cutoff] * self.n_front_rays + [self.side_ray_cutoff] * self.n_side_rays,
            dtype=np.float32,
        )
        self.frame_skip = int(frame_skip)
        self.target_laps = int(target_laps)
        self.max_steps = int(max_steps)

        valid_modes = ("rolling", "grid", "demo")
        if start_mode not in valid_modes:
            raise ValueError(f"Unknown start_mode '{start_mode}'. Choose from {valid_modes}")
        self.start_mode = start_mode

        self.sensor_noise = bool(sensor_noise)
        self.sensor_noise_std = float(sensor_noise_std)
        self.bearing_noise_std = float(bearing_noise_std)

        # Race reward weights (strict hierarchy: 1st > 2nd clean > car collision > wall crash)
        self.first_place_prize = float(first_place_prize)
        self.losing_penalty = float(losing_penalty)
        self.lead_reward = float(lead_reward)
        self.trail_penalty = float(trail_penalty)
        self.overtake_bonus = float(overtake_bonus)
        self.overtaken_penalty = float(overtaken_penalty)
        self.overtake_margin_m = 1.2
        self.overtake_cooldown_steps = 120
        self.crash_penalty = float(crash_penalty)
        self.car_collision_penalty = float(car_collision_penalty)
        self.min_speed = float(min_speed)
        self.stall_penalty = float(stall_penalty)
        self.torque_control = bool(torque_control)
        self.continue_on_crash = bool(continue_on_crash)
        if obs_mode not in ("raycast", "vision"):
            raise ValueError(f"Unknown obs_mode '{obs_mode}'. Choose 'raycast' or 'vision'.")
        self.obs_mode = str(obs_mode)
        self.image_size = int(image_size)
        self.vision_pano = bool(vision_pano)
        self.image_height = self.image_size
        self.side_image_width = self.image_size // 2
        self.image_width = (2 * self.image_size) if self.vision_pano else self.image_size
        self.action_repeat = max(1, int(action_repeat))
        self._renderer: Optional[mujoco.Renderer] = shared_renderer
        self._side_renderer: Optional[mujoco.Renderer] = shared_side_renderer
        self._owns_renderer: bool = shared_renderer is None
        self._owns_side_renderer: bool = shared_side_renderer is None

        default_spd = 5.5 if self.torque_control else 3.8
        self.speed_mean = float(speed_mean) if speed_mean is not None else default_spd
        self.speed_std = max(0.0, float(speed_std))
        self._fixed_car_max_speeds: Optional[Tuple[float, ...]] = None

        if car_max_speeds is not None:
            if len(car_max_speeds) == self.num_cars:
                self._fixed_car_max_speeds = tuple(float(s) for s in car_max_speeds)
            elif len(car_max_speeds) == 2 and self.num_cars > 2:
                self._fixed_car_max_speeds = (float(car_max_speeds[0]),) + tuple(
                    float(car_max_speeds[1]) for _ in range(self.num_cars - 1)
                )
            else:
                raise ValueError(
                    f"car_max_speeds length ({len(car_max_speeds)}) must be 2 or num_cars ({self.num_cars})"
                )
            self.car_max_speeds = list(self._fixed_car_max_speeds)
        else:
            self.car_max_speeds = [self.speed_mean for _ in range(self.num_cars)]

        self.max_steer_rad = float(np.clip(max_steer_rad, 0.1, 0.6))
        self.tire_grip_scale = float(tire_grip_scale)
        self.motor_power_scale = float(motor_power_scale)
        # Handicap head start (meters):
        #   > 0 : All rivals (cars 1..N-1) start ahead of Car 0 (RED must cover more distance!)
        #   < 0 : Car 0 (RED) starts ahead by |head_start_m|
        self.head_start_m = float(head_start_m)

        # Build MuJoCo model & centerline geometry
        self.xml_str, self.track_geom = build_race_mjcf_xml(
            track=self.track_config,
            n_rays=self.n_front_rays,
            fov_deg=self.fov_deg,
            side_ray_angles_deg=self.side_ray_angles_deg,
            torque_control=self.torque_control,
            num_cars=self.num_cars,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)

        # Apply static motor power & tire grip overrides; per-episode speed drag
        # is refreshed on every reset() via _apply_car_speeds().
        self.aero_drag_coefs = np.zeros(self.num_cars, dtype=np.float64)
        for i in range(self.num_cars):
            base = 4 * i
            if self.torque_control:
                if self.motor_power_scale != 1.0:
                    self.model.actuator_gear[base + 0, 0] *= self.motor_power_scale
                    self.model.actuator_gear[base + 1, 0] *= self.motor_power_scale
            else:
                if self.motor_power_scale != 1.0:
                    self.model.actuator_forcerange[base + 0] *= self.motor_power_scale
                    self.model.actuator_forcerange[base + 1] *= self.motor_power_scale
        self._apply_car_speeds()

        if self.tire_grip_scale != 1.0:
            for prefix in self.car_prefixes:
                for w in ("fl_wheel_geom", "fr_wheel_geom", "rl_wheel_geom", "rr_wheel_geom"):
                    gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_{w}")
                    self.model.geom_friction[gid, 0] *= self.tire_grip_scale

        self.target_race_dist = float(self.target_laps) * self.track_geom.total_length
        # 21 dist + 21 is_car + 2 near + 2 far + gap + lap_prog = 48 dims (invariant to N!)
        self.raycast_obs_dim = 2 * self.n_rays + 6
        self.obs_dim = self.raycast_obs_dim
        self.act_dim = 2
        self.ego_cam_names: List[str] = [f"{prefix}_ego_cam" for prefix in self.car_prefixes]
        self.left_cam_names: List[str] = [f"{prefix}_left_cam" for prefix in self.car_prefixes]
        self.right_cam_names: List[str] = [f"{prefix}_right_cam" for prefix in self.car_prefixes]
        if self.obs_mode == "vision":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model, height=self.image_height, width=self.image_size
                )
            if self.vision_pano and self._side_renderer is None:
                self._side_renderer = mujoco.Renderer(
                    self.model, height=self.image_height, width=self.side_image_width
                )

        # Cache per-car MuJoCo IDs & qpos/qvel addresses
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.wall_geom_ids = set()
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname and gname.startswith("wall_"):
                self.wall_geom_ids.add(gid)

        self.chassis_body_ids: List[int] = []
        self.chassis_geom_ids: List[int] = []
        self.car_all_geom_ids: List[set[int]] = []
        self.geom_to_car: Dict[int, int] = {}
        self.ray_site_ids: List[List[int]] = []
        self.free_qpos_adrs: List[int] = []
        self.free_qvel_adrs: List[int] = []
        self.fl_steer_qpos_adrs: List[int] = []
        self.fr_steer_qpos_adrs: List[int] = []

        for i, prefix in enumerate(self.car_prefixes):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_chassis")
            cgid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_chassis_geom")
            self.chassis_body_ids.append(bid)
            self.chassis_geom_ids.append(cgid)

            car_geoms = {cgid}
            for w in ("fl_wheel_geom", "fr_wheel_geom", "rl_wheel_geom", "rr_wheel_geom"):
                wgid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_{w}")
                car_geoms.add(wgid)
            self.car_all_geom_ids.append(car_geoms)
            for gid in car_geoms:
                self.geom_to_car[gid] = i

            self.ray_site_ids.append(
                [
                    mujoco.mj_name2id(
                        self.model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_ray_site_{k}"
                    )
                    for k in range(self.n_rays)
                ]
            )

            fj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_free")
            self.free_qpos_adrs.append(int(self.model.jnt_qposadr[fj]))
            self.free_qvel_adrs.append(int(self.model.jnt_dofadr[fj]))

            flj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_fl_steer_j")
            frj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_fr_steer_j")
            self.fl_steer_qpos_adrs.append(int(self.model.jnt_qposadr[flj]))
            self.fr_steer_qpos_adrs.append(int(self.model.jnt_qposadr[frj]))

        self.np_random = np.random.default_rng()
        self._geomid_buf = np.zeros(1, dtype=np.int32)

        # Episode state
        self.step_count = 0
        self.alive = np.ones(self.num_cars, dtype=bool)
        self.prev_s = np.zeros(self.num_cars, dtype=np.float64)
        self.race_progress = np.zeros(self.num_cars, dtype=np.float64)
        self.ahead_matrix = np.zeros((self.num_cars, self.num_cars), dtype=bool)
        self.last_overtake_step = np.full((self.num_cars, self.num_cars), -9999, dtype=np.int32)
        self.clean_overtakes = 0
        self.prev_actions = np.zeros((self.num_cars, 2), dtype=np.float32)
        self.last_raw_rays = np.tile(self.ray_cutoffs[None, :], (self.num_cars, 1))
        self.last_hit_is_car = np.zeros((self.num_cars, self.n_rays), dtype=np.float32)
        self.last_raycast_obs = np.zeros((self.num_cars, self.raycast_obs_dim), dtype=np.float32)
        self.last_min_wall_dist = np.full((self.num_cars,), self.ray_cutoff, dtype=np.float32)
        self.last_frames_u8 = np.zeros(
            (self.num_cars, 3, self.image_height, self.image_width), dtype=np.uint8
        )

        self.reset()

    def close(self) -> None:
        """Release offscreen MuJoCo renderer resources if owned by this env."""
        if self._renderer is not None and self._owns_renderer:
            self._renderer.close()
        self._renderer = None
        if self._side_renderer is not None and self._owns_side_renderer:
            self._side_renderer.close()
        self._side_renderer = None

    def _apply_car_speeds(self) -> None:
        """Apply ``self.car_max_speeds`` to each car's aero drag or velocity actuator."""
        for i in range(self.num_cars):
            base = 4 * i
            v_top = max(1.5, float(self.car_max_speeds[i]))
            if self.torque_control:
                gear_i = float(self.model.actuator_gear[base + 0, 0])
                f_net = max(10.0, (2.0 * gear_i / 0.10) - 4.0 * v_top)
                self.aero_drag_coefs[i] = f_net / (v_top * v_top)
            else:
                omega_max = max(40.0, v_top / 0.10 + 5.0)
                self.model.actuator_ctrlrange[base + 0] = [-omega_max, omega_max]
                self.model.actuator_ctrlrange[base + 1] = [-omega_max, omega_max]

    def _park_dnf_car(self, car_idx: int) -> None:
        """Move a crashed/DNF car off-track so it never blocks surviving racers."""
        qadr = self.free_qpos_adrs[car_idx]
        vadr = self.free_qvel_adrs[car_idx]
        self.data.qpos[qadr] = -160.0 - 4.0 * car_idx
        self.data.qpos[qadr + 1] = 0.0
        self.data.qpos[qadr + 2] = 0.16
        self.data.qpos[qadr + 3] = 1.0
        self.data.qpos[qadr + 4 : qadr + 7] = 0.0
        # Zero all 12 DOFs (chassis freejoint + 2 steer + 4 wheel spins)
        self.data.qvel[vadr : vadr + 12] = 0.0
        base = 4 * car_idx
        self.data.ctrl[base : base + 4] = 0.0
        bid = self.chassis_body_ids[car_idx]
        self.data.xfrc_applied[bid, :] = 0.0

    @property
    def dt(self) -> float:
        """Wall-clock simulation time per policy step (0.05 s * action_repeat)."""
        return float(self.model.opt.timestep) * self.frame_skip * self.action_repeat

    def _get_car_pose_2d(self, car_idx: int) -> Tuple[float, float, float]:
        qadr = self.free_qpos_adrs[car_idx]
        x = float(self.data.qpos[qadr])
        y = float(self.data.qpos[qadr + 1])
        yaw = _quat_to_yaw(self.data.qpos[qadr + 3 : qadr + 7])
        return x, y, yaw

    def _cast_car_rays(self, car_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cast all ``n_rays`` rays for ``car_idx`` using ``mj_ray``.

        Returns:
            ``(distances_m [n_rays], is_car_hit [n_rays])`` where ``is_car_hit[k] == 1.0``
            iff ray ``k`` hit ANY rival car within ``ray_cutoffs[k]``.
        """
        own_body = self.chassis_body_ids[car_idx]
        dists = np.empty(self.n_rays, dtype=np.float32)
        is_car = np.zeros(self.n_rays, dtype=np.float32)

        for k, sid in enumerate(self.ray_site_ids[car_idx]):
            origin = self.data.site_xpos[sid]
            direction = self.data.site_xmat[sid].reshape(3, 3)[:, 2]
            cutoff_k = float(self.ray_cutoffs[k])
            d = mujoco.mj_ray(
                self.model,
                self.data,
                origin,
                direction,
                None,
                1,
                own_body,
                self._geomid_buf,
            )
            gid = int(self._geomid_buf[0])
            if d < 0.0 or d > cutoff_k:
                dists[k] = cutoff_k
            else:
                dists[k] = float(d)
                hit_car = self.geom_to_car.get(gid, -1)
                if hit_car >= 0 and hit_car != car_idx:
                    is_car[k] = 1.0
        return dists, is_car

    def _get_obs_all(self) -> np.ndarray:
        """Build egocentric partial observations ``[N, obs_dim]`` with sensor noise."""
        obs = np.empty((self.num_cars, self.obs_dim), dtype=np.float32)

        # Precompute sorted race progress among ALIVE cars for 1st/2nd gap feature
        alive_idx = [i for i in range(self.num_cars) if self.alive[i]]
        if len(alive_idx) >= 2:
            alive_sorted = sorted(alive_idx, key=lambda idx: -float(self.race_progress[idx]))
            leader_idx = alive_sorted[0]
            best_prog = float(self.race_progress[leader_idx])
            second_prog = float(self.race_progress[alive_sorted[1]])
        elif len(alive_idx) == 1:
            leader_idx = alive_idx[0]
            best_prog = float(self.race_progress[leader_idx])
            second_prog = best_prog
        else:
            leader_idx = 0
            best_prog = float(self.race_progress[0])
            second_prog = best_prog

        for i in range(self.num_cars):
            raw_dists, is_car = self._cast_car_rays(i)
            self.last_raw_rays[i] = raw_dists
            self.last_hit_is_car[i] = is_car

            norm_rays = raw_dists / self.ray_cutoffs
            if self.sensor_noise and self.sensor_noise_std > 0.0:
                noise = self.np_random.normal(
                    0.0, self.sensor_noise_std, size=norm_rays.shape
                ).astype(np.float32)
                norm_rays = np.clip(norm_rays + noise, 0.0, 1.0)

            x, y, yaw = self._get_car_pose_2d(i)
            s_curr = float(self.prev_s[i])

            # Egocentric near (+5.0 m) and far (+11.5 m) branch-aware track lookahead cues
            nx, ny = self.track_geom.lookahead_point(x, y, s_curr, 5.0)
            fx, fy = self.track_geom.lookahead_point(x, y, s_curr, 11.5)
            bear_near = _wrap_angle(math.atan2(ny - y, nx - x) - yaw)
            bear_far = _wrap_angle(math.atan2(fy - y, fx - x) - yaw)
            if self.sensor_noise and self.bearing_noise_std > 0.0:
                bear_near = _wrap_angle(
                    bear_near + float(self.np_random.normal(0.0, self.bearing_noise_std))
                )
                bear_far = _wrap_angle(
                    bear_far + float(self.np_random.normal(0.0, self.bearing_noise_std))
                )

            # Leader measures gap ahead of 2nd place; everyone else measures gap behind 1st
            ref_prog = second_prog if i == leader_idx else best_prog
            gap = float(np.clip((self.race_progress[i] - ref_prog) / 20.0, -1.0, 1.0))
            lap_frac = float(np.clip(self.race_progress[i] / self.target_race_dist, 0.0, 1.0))

            n = self.n_rays
            obs[i, :n] = norm_rays
            obs[i, n : 2 * n] = is_car
            obs[i, 2 * n] = math.sin(bear_near)
            obs[i, 2 * n + 1] = math.cos(bear_near)
            obs[i, 2 * n + 2] = math.sin(bear_far)
            obs[i, 2 * n + 3] = math.cos(bear_far)
            obs[i, 2 * n + 4] = gap
            obs[i, 2 * n + 5] = lap_frac

            wall_mask = is_car < 0.5
            self.last_min_wall_dist[i] = (
                float(np.min(raw_dists[wall_mask]))
                if np.any(wall_mask)
                else float(self.ray_cutoff)
            )

        self.last_raycast_obs = obs
        return obs

    def get_side_rays(self) -> np.ndarray:
        """Return normalized noisy side flank ray distances ``[N, n_side_rays]`` in ``[0, 1]``."""
        return self.last_raycast_obs[:, self.n_front_rays : self.n_rays].copy()

    def _render_vision_all(self) -> np.ndarray:
        """Render egocentric RGB frames ``[N, 3, H, W]`` normalized to ``[0, 1]``.

        When ``vision_pano=True``, horizontally stitches ``[Left | Front | Right]``
        using ``(H, H/2)`` side cams and ``(H, H)`` front cam -> ``[N, 3, H, 2*H]``.
        """
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.image_height, width=self.image_size
            )
        if self.vision_pano and self._side_renderer is None:
            self._side_renderer = mujoco.Renderer(
                self.model, height=self.image_height, width=self.side_image_width
            )
        frames_u8 = np.zeros(
            (self.num_cars, 3, self.image_height, self.image_width), dtype=np.uint8
        )
        for i in range(self.num_cars):
            if not self.alive[i]:
                continue
            self._renderer.update_scene(self.data, camera=self.ego_cam_names[i])
            front_hwc = self._renderer.render()  # [H, H, 3] uint8
            if self.vision_pano:
                assert self._side_renderer is not None
                self._side_renderer.update_scene(self.data, camera=self.left_cam_names[i])
                left_hwc = self._side_renderer.render()  # [H, H/2, 3] uint8
                self._side_renderer.update_scene(self.data, camera=self.right_cam_names[i])
                right_hwc = self._side_renderer.render()  # [H, H/2, 3] uint8
                rgb_hwc = np.concatenate([left_hwc, front_hwc, right_hwc], axis=1)  # [H, 2*H, 3]
            else:
                rgb_hwc = front_hwc
            frames_u8[i] = np.transpose(rgb_hwc, (2, 0, 1))  # -> [3, H, W]
        self.last_frames_u8 = frames_u8
        return frames_u8.astype(np.float32) * (1.0 / 255.0)

    def _get_mode_obs(self) -> np.ndarray:
        """Return raycast vector ``[N, 48]`` or egocentric RGB ``[N, 3, H, W]`` per ``obs_mode``."""
        ray_obs = self._get_obs_all()
        if self.obs_mode == "vision":
            return self._render_vision_all()
        return ray_obs

    def get_true_state(self) -> Dict[str, Any]:
        """Return FULL underlying Markov state for all N cars (telemetry only!)."""
        cars = []
        for i in range(self.num_cars):
            x, y, yaw = self._get_car_pose_2d(i)
            qadr = self.free_qpos_adrs[i]
            vadr = self.free_qvel_adrs[i]
            vx, vy = float(self.data.qvel[vadr]), float(self.data.qvel[vadr + 1])
            wz = float(self.data.qvel[vadr + 5])
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            fwd_spd = vx * cos_y + vy * sin_y
            lat_slip = -vx * sin_y + vy * cos_y
            steer = 0.5 * (
                float(self.data.qpos[self.fl_steer_qpos_adrs[i]])
                + float(self.data.qpos[self.fr_steer_qpos_adrs[i]])
            )
            cars.append(
                {
                    "name": self.car_names[i],
                    "x": x,
                    "y": y,
                    "z": float(self.data.qpos[qadr + 2]),
                    "yaw_rad": yaw,
                    "forward_speed": fwd_spd,
                    "lateral_slip": lat_slip,
                    "yaw_rate": wz,
                    "steer_rad": steer,
                    "progress_m": float(self.race_progress[i]),
                    "progress_pct": float(100.0 * self.race_progress[i] / self.target_race_dist),
                    "alive": bool(self.alive[i]),
                    "max_speed": float(self.car_max_speeds[i]),
                }
            )
        # Rank alive cars first by progress, then DNF cars by progress
        order = sorted(
            range(self.num_cars),
            key=lambda idx: (0 if self.alive[idx] else 1, -float(self.race_progress[idx])),
        )
        return {
            "cars": cars,
            "order": order,
            "leader": self.car_names[order[0]],
            "alive_count": int(np.sum(self.alive)),
            "qpos_dim": int(self.model.nq),
            "qvel_dim": int(self.model.nv),
        }

    def _check_collisions(self) -> Tuple[List[bool], List[bool]]:
        """Inspect ``data.ncon`` for per-car wall crashes AND per-car car-to-car hits."""
        wall_crashed = [False] * self.num_cars
        car_collided = [False] * self.num_cars

        for idx in range(self.data.ncon):
            con = self.data.contact[idx]
            g1, g2 = int(con.geom1), int(con.geom2)

            c1 = self.geom_to_car.get(g1, -1)
            c2 = self.geom_to_car.get(g2, -1)

            # Car-to-car collision between two distinct cars
            if c1 >= 0 and c2 >= 0 and c1 != c2:
                car_collided[c1] = True
                car_collided[c2] = True
                continue

            # Chassis-to-wall or flip-to-floor crash
            if c1 >= 0 and g1 == self.chassis_geom_ids[c1]:
                if g2 in self.wall_geom_ids or g2 == self.floor_geom_id:
                    wall_crashed[c1] = True
            elif c2 >= 0 and g2 == self.chassis_geom_ids[c2]:
                if g1 in self.wall_geom_ids or g1 == self.floor_geom_id:
                    wall_crashed[c2] = True

        return wall_crashed, car_collided

    def _place_car(self, car_idx: int, x: float, y: float, yaw: float) -> None:
        qadr = self.free_qpos_adrs[car_idx]
        self.data.qpos[qadr] = x
        self.data.qpos[qadr + 1] = y
        self.data.qpos[qadr + 2] = 0.16
        self.data.qpos[qadr + 3] = math.cos(0.5 * yaw)
        self.data.qpos[qadr + 4] = 0.0
        self.data.qpos[qadr + 5] = 0.0
        self.data.qpos[qadr + 6] = math.sin(0.5 * yaw)

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.alive = np.ones(self.num_cars, dtype=bool)

        # Sample randomized per-car top speeds N(speed_mean, speed_std) so trailing
        # cars physically get overtaking pace opportunities!
        if self._fixed_car_max_speeds is not None:
            self.car_max_speeds = list(self._fixed_car_max_speeds)
        elif self.speed_std > 0.0:
            sampled = self.np_random.normal(self.speed_mean, self.speed_std, size=self.num_cars)
            self.car_max_speeds = [float(np.clip(v, 3.2, 7.8)) for v in sampled]
        else:
            self.car_max_speeds = [self.speed_mean for _ in range(self.num_cars)]
        self._apply_car_speeds()

        if self.start_mode == "rolling":
            s_base = float(self.np_random.uniform(0.0, self.track_geom.total_length))
            yaw_jitter_scale = math.radians(10.0)
        else:
            s_base = 1.8
            yaw_jitter_scale = math.radians(4.0) if self.start_mode == "grid" else 0.0

        lat_offset = min(1.05, 0.36 * self.track_config.track_half_width)
        row_spacing = 2.4

        hs = float(
            np.clip(self.head_start_m, -0.6 * self.target_race_dist, 0.6 * self.target_race_dist)
        )

        # Build grid offsets along arc-length s and lateral lane signs
        if abs(hs) > 1e-3:
            # Pursuit handicap: Car 0 (RED) vs pack of rivals offset by head_start_m
            start_offsets = np.zeros(self.num_cars, dtype=np.float64)
            col_signs = np.ones(self.num_cars, dtype=np.float64)
            lane_flip = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
            if hs > 0.0:
                start_offsets[0] = 0.0
                col_signs[0] = lane_flip
                for i in range(1, self.num_cars):
                    row = (i - 1) // 2
                    col = (i - 1) % 2
                    start_offsets[i] = hs + row * row_spacing
                    col_signs[i] = lane_flip if col == 0 else -lane_flip
            else:
                start_offsets[0] = -hs
                col_signs[0] = lane_flip
                for i in range(1, self.num_cars):
                    row = (i - 1) // 2
                    col = (i - 1) % 2
                    start_offsets[i] = row * row_spacing
                    col_signs[i] = lane_flip if col == 0 else -lane_flip
        else:
            # Fair randomized 2-wide F1 starting grid across all N cars
            # (automatically staggers into single-file spacing inside narrow bottlenecks!)
            slot_perm = self.np_random.permutation(self.num_cars)
            start_offsets = np.zeros(self.num_cars, dtype=np.float64)
            col_signs = np.ones(self.num_cars, dtype=np.float64)
            min_local_hw = min(
                self.track_geom.half_width_at_s(s_base + k * 2.0)
                for k in range(max(2, self.num_cars))
            )
            narrow_spawn = min_local_hw < 2.65
            for i in range(self.num_cars):
                slot = int(slot_perm[i])
                row = slot // 2
                col = slot % 2
                stagger = float(self.np_random.uniform(-0.25, 0.25)) if self.start_mode == "rolling" else 0.0
                if narrow_spawn:
                    start_offsets[i] = slot * 2.1 + stagger
                else:
                    start_offsets[i] = row * row_spacing + stagger
                col_signs[i] = 1.0 if col == 0 else -1.0

        for i in range(self.num_cars):
            s_car = s_base + float(start_offsets[i])
            cx, cy, chdg = self.track_geom.point_at_s(s_car)
            nx, ny = -math.sin(chdg), math.cos(chdg)
            hw_i = self.track_geom.half_width_at_s(s_car)
            ihw_i = self.track_geom.island_half_width_at_s(s_car, pad_m=1.4)
            if ihw_i > 0.0:
                # Spawn cleanly down the center of the car's assigned branch (never inside island!)
                lat_i = float(col_signs[i]) * 0.5 * (ihw_i + hw_i)
            else:
                lat_i = float(col_signs[i]) * min(lat_offset, 0.36 * hw_i)
            x = cx + lat_i * nx
            y = cy + lat_i * ny
            # Reduce yaw jitter slightly inside tight bottlenecks/branches for 100% clean spawns
            local_clear = (hw_i - ihw_i) if ihw_i > 0.0 else hw_i
            yaw_lim = yaw_jitter_scale * min(1.0, max(0.35, (local_clear - 1.0) / 1.5))
            yaw = _wrap_angle(
                chdg
                + (
                    float(self.np_random.uniform(-yaw_lim, yaw_lim))
                    if yaw_lim > 0
                    else 0.0
                )
            )
            self._place_car(i, x, y, yaw)

        mujoco.mj_forward(self.model, self.data)

        # Initialize progress tracking: cars further up the grid start with their
        # exact offset so EVERY car races to the exact same physical finish line!
        min_off = float(np.min(start_offsets))
        for i in range(self.num_cars):
            x, y, _ = self._get_car_pose_2d(i)
            s_i, _, _ = self.track_geom.project(x, y)
            self.prev_s[i] = s_i
            self.race_progress[i] = float(start_offsets[i] - min_off) if abs(hs) > 1e-3 else float(start_offsets[i])

        self.prev_actions.fill(0.0)
        self.step_count = 0
        # Pairwise order matrix for hysteresis-protected clean overtake tracking
        self.ahead_matrix = self.race_progress[:, None] > self.race_progress[None, :]
        self.last_overtake_step.fill(-9999)
        self.clean_overtakes = 0

        obs = self._get_mode_obs()
        info = {
            "winner": None,
            "winner_idx": None,
            "wall_crashed": [False] * self.num_cars,
            "car_collided": [False] * self.num_cars,
            "car_collision": False,
            "race_over": False,
            "active_mask": np.ones(self.num_cars, dtype=np.float32),
            "step_count": 0,
            "raycast_obs": self.last_raycast_obs.copy(),
            "min_wall_dist": self.last_min_wall_dist.copy(),
            "true_state": self.get_true_state(),
        }
        return obs, info

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        acts = np.asarray(actions, dtype=np.float32).reshape(self.num_cars, 2)
        acts_clip = np.clip(acts, -1.0, 1.0)
        active_before = self.alive.copy()

        # Apply controls to ALIVE cars (DNF cars stay parked with zero ctrl)
        for i in range(self.num_cars):
            base = 4 * i
            if not self.alive[i]:
                self.data.ctrl[base : base + 4] = 0.0
                continue
            if self.torque_control:
                drive_cmd = float(acts_clip[i, 0])
            else:
                drive_cmd = float(acts_clip[i, 0]) * (self.car_max_speeds[i] / 0.10)
            steer_cmd = float(acts_clip[i, 1]) * self.max_steer_rad
            self.data.ctrl[base + 0] = drive_cmd
            self.data.ctrl[base + 1] = drive_cmd
            self.data.ctrl[base + 2] = steer_cmd
            self.data.ctrl[base + 3] = steer_cmd

        wall_crashed = [False] * self.num_cars
        car_collided = [False] * self.num_cars
        total_substeps = self.frame_skip * self.action_repeat
        for _ in range(total_substeps):
            if self.torque_control:
                for i in range(self.num_cars):
                    bid = self.chassis_body_ids[i]
                    if not self.alive[i]:
                        self.data.xfrc_applied[bid, :] = 0.0
                        continue
                    vadr = self.free_qvel_adrs[i]
                    vx = float(self.data.qvel[vadr])
                    vy = float(self.data.qvel[vadr + 1])
                    spd = math.hypot(vx, vy)
                    cd = float(self.aero_drag_coefs[i])
                    self.data.xfrc_applied[bid, 0] = -cd * spd * vx
                    self.data.xfrc_applied[bid, 1] = -cd * spd * vy
            mujoco.mj_step(self.model, self.data)
            wc, cc = self._check_collisions()
            new_crash = False
            for i in range(self.num_cars):
                if not self.alive[i]:
                    continue
                if wc[i]:
                    wall_crashed[i] = True
                    new_crash = True
                if cc[i]:
                    car_collided[i] = True
                    new_crash = True
            if new_crash:
                if self.continue_on_crash:
                    # Immediately park newly DNF'd car(s) off-track and keep stepping survivors!
                    for i in range(self.num_cars):
                        if wall_crashed[i] or car_collided[i]:
                            self.alive[i] = False
                            self._park_dnf_car(i)
                    mujoco.mj_forward(self.model, self.data)
                else:
                    break

        mujoco.mj_kinematics(self.model, self.data)
        self.step_count += 1

        # Update wrapped arc-length race progress for ALIVE cars only
        L = self.track_geom.total_length
        delta_s = np.zeros(self.num_cars, dtype=np.float64)
        for i in range(self.num_cars):
            if not self.alive[i]:
                continue
            x, y, _ = self._get_car_pose_2d(i)
            new_s, _, _ = self.track_geom.project(x, y)
            ds = new_s - self.prev_s[i]
            if ds < -0.5 * L:
                ds += L
            elif ds > 0.5 * L:
                ds -= L
            self.prev_s[i] = new_s
            delta_s[i] = ds
            self.race_progress[i] += ds

        obs = self._get_mode_obs()
        true_state = self.get_true_state()

        any_wall = any(wall_crashed)
        any_car_hit = any(car_collided)

        # Check race finish among surviving alive cars
        finished_indices = [
            i
            for i in range(self.num_cars)
            if self.alive[i] and (self.race_progress[i] >= self.target_race_dist)
        ]
        winner: Optional[int] = None
        if finished_indices:
            winner = max(finished_indices, key=lambda idx: float(self.race_progress[idx]))

        all_dnf = not bool(np.any(self.alive))
        timeout = (
            winner is None
            and not all_dnf
            and (self.continue_on_crash or (not any_wall and not any_car_hit))
            and self.step_count >= self.max_steps
        )

        # Compute per-car step rewards (only for cars active at the start of this step)
        rewards = np.zeros(self.num_cars, dtype=np.float32)
        terminated = np.zeros(self.num_cars, dtype=bool)
        truncated = np.zeros(self.num_cars, dtype=bool)

        alive_idx = [i for i in range(self.num_cars) if self.alive[i]]
        live_leader: Optional[int] = None
        if len(alive_idx) >= 2:
            alive_sorted = sorted(alive_idx, key=lambda idx: -float(self.race_progress[idx]))
            top_a, sec_a = alive_sorted[0], alive_sorted[1]
            if (self.race_progress[top_a] - self.race_progress[sec_a]) > 0.05:
                live_leader = top_a
        elif len(alive_idx) == 1:
            live_leader = alive_idx[0]

        for i in range(self.num_cars):
            if not active_before[i]:
                continue
            r_prog = 2.5 * float(delta_s[i])
            r_time = -0.02
            r_smooth = -0.005 * float(np.sum((acts_clip[i] - self.prev_actions[i]) ** 2))

            # Wall-only clearance penalty (don't penalize tight wheel-to-wheel passing!)
            wall_mask = self.last_hit_is_car[i] < 0.5
            min_wall_ray = (
                float(np.min(self.last_raw_rays[i][wall_mask]))
                if np.any(wall_mask)
                else float(self.ray_cutoff)
            )
            r_clear = (
                -0.08 * (1.0 - min_wall_ray / 0.85)
                if (self.alive[i] and min_wall_ray < 0.85)
                else 0.0
            )

            fwd_spd = float(true_state["cars"][i]["forward_speed"])
            r_stall = (
                -self.stall_penalty
                if (self.alive[i] and self.stall_penalty > 0.0 and self.step_count > 5 and fwd_spd < self.min_speed)
                else 0.0
            )

            r_pos = 0.0
            if self.alive[i] and live_leader is not None:
                r_pos = self.lead_reward if i == live_leader else -self.trail_penalty

            rewards[i] = float(r_prog + r_time + r_smooth + r_clear + r_stall + r_pos)

        # Clean pairwise overtake rewards with 1.2 m hysteresis + 120-step cooldown
        # (prevents DNF-phantom overtakes and side-by-side ping-pong farming!)
        step_overtakes: List[Tuple[int, int]] = []
        if self.overtake_bonus > 0.0 or self.overtaken_penalty > 0.0:
            for i in range(self.num_cars):
                if not self.alive[i] or wall_crashed[i] or car_collided[i]:
                    continue
                for j in range(self.num_cars):
                    if i == j or not self.alive[j] or wall_crashed[j] or car_collided[j]:
                        continue
                    if (
                        not self.ahead_matrix[i, j]
                        and (self.race_progress[i] - self.race_progress[j]) > self.overtake_margin_m
                    ):
                        self.ahead_matrix[i, j] = True
                        self.ahead_matrix[j, i] = False
                        if (self.step_count - int(self.last_overtake_step[i, j])) >= self.overtake_cooldown_steps:
                            rewards[i] += self.overtake_bonus
                            rewards[j] -= self.overtaken_penalty
                            self.last_overtake_step[i, j] = self.step_count
                            self.clean_overtakes += 1
                            step_overtakes.append((i, j))

        # Apply crash penalties immediately to any car that crashed on THIS step
        for i in range(self.num_cars):
            if wall_crashed[i]:
                rewards[i] -= self.crash_penalty
                terminated[i] = True
            elif car_collided[i]:
                rewards[i] -= self.car_collision_penalty
                terminated[i] = True

        # Race-wide endings: 1st place winner, all DNF, timeout, or legacy stop-on-crash
        race_over = False
        if winner is not None:
            race_over = True
            for i in range(self.num_cars):
                if not active_before[i] or terminated[i]:
                    continue
                if i == winner:
                    rewards[i] += self.first_place_prize
                else:
                    rewards[i] -= self.losing_penalty
                terminated[i] = True
        elif all_dnf:
            race_over = True
        elif (not self.continue_on_crash) and (any_wall or any_car_hit):
            race_over = True
            for i in range(self.num_cars):
                if active_before[i] and not terminated[i]:
                    truncated[i] = True
        elif timeout:
            race_over = True
            for i in range(self.num_cars):
                if active_before[i] and not terminated[i]:
                    rewards[i] -= 10.0 if (live_leader is not None and i == live_leader) else 30.0
                    truncated[i] = True

        self.prev_actions = np.where(self.alive[:, None], acts_clip, 0.0)

        info = {
            "winner": None if winner is None else self.car_names[winner],
            "winner_idx": winner,
            "wall_crashed": wall_crashed,
            "car_collided": car_collided,
            "car_collision": any_car_hit,
            "timeout": timeout,
            "all_dnf": all_dnf,
            "race_over": race_over,
            "active_mask": active_before.astype(np.float32),
            "alive_count": int(np.sum(self.alive)),
            "step_count": self.step_count,
            "progress_m": self.race_progress.copy(),
            "overtakes": step_overtakes,
            "clean_overtakes": self.clean_overtakes,
            "raycast_obs": self.last_raycast_obs.copy(),
            "min_wall_dist": self.last_min_wall_dist.copy(),
            "true_state": true_state,
        }
        return obs, rewards, terminated, truncated, info
