"""Gymnasium POMDP wrapper for the MuJoCo 4-wheel autonomous car environment.

True Environment State (s_t) vs Agent Observation (o_t)
-------------------------------------------------------
Understanding this distinction is the core of a POMDP:

1. TRUE UNDERLYING STATE s_t (Markov state inside MuJoCo ``MjData``):
   - ``qpos`` (13 dims):
       * Chassis 3D position (x, y, z)
       * Chassis 3D orientation quaternion (qw, qx, qy, qz) -> yaw, pitch, roll
       * Front-left & front-right steering hinge angles (fl_steer_j, fr_steer_j)
       * Four wheel spin angles (fl_spin, fr_spin, rl_spin, rr_spin)
   - ``qvel`` (12 dims):
       * Chassis 3D linear velocity (vx, vy, vz)  <-- HIDDEN from agent!
       * Chassis 3D angular velocity (wx, wy, wz) <-- HIDDEN from agent!
       * Steering hinge angular velocities        <-- HIDDEN from agent!
       * Four wheel spin angular velocities       <-- HIDDEN from agent!
   - Static world layout:
       * Exact obstacle coordinates, outer wall boundaries, goal position.

2. AGENT OBSERVATION o_t in R^(n_rays + 3) = R^18 (partial, egocentric):
   - ``o_t[0 : n_rays]``: 15 forward-facing rangefinder distances spanning
     [-60 deg, +60 deg], cutoff at 15.0 m, normalized to [0, 1] (with optional
     Gaussian sensor noise sigma=0.02).
   - ``o_t[n_rays]``:     Normalized distance to goal: clip(dist / 30.0, 0, 1).
   - ``o_t[n_rays + 1]``: sin(bearing) where bearing = atan2(dy, dx) - yaw.
   - ``o_t[n_rays + 2]``: cos(bearing).

Because linear velocity, yaw rate, wheel steering angles, and rear/side
surroundings are excluded from ``o_t``, a reactive MLP policy cannot tell if
the car is moving fast, drifting, or turning. Instead, our Causal Transformer
receives a rolling window of ``[o_t, a_{t-1}, r_{t-1}]`` tokens to infer these
hidden state variables online.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .assets import ArenaConfig, build_mjcf_xml, get_arena_config


def _wrap_angle(angle_rad: float) -> float:
    """Wrap an angle in radians to the interval [-pi, +pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _quat_to_yaw(quat_wxyz: np.ndarray) -> float:
    """Extract yaw (rotation about world +Z) from a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class MuJoCoCarPOMDP(gym.Env):
    """Headless-capable MuJoCo POMDP environment for autonomous car navigation.

    Action Space ``a_t in [-1, 1]^2``:
        - ``a_t[0]``: throttle/brake command -> mapped to ``drive_cmd = a_0 * 35.0`` rad/s
        - ``a_t[1]``: steering target        -> mapped to ``steer_cmd = a_1 * 0.6`` rad

    Observation Space ``o_t in R^(n_rays + 3)``:
        - ``[ray_0, ..., ray_{n_rays-1}]`` normalized to ``[0, 1]``
        - ``clip(dist_to_goal / 30.0, 0, 1)``
        - ``sin(bearing)``, ``cos(bearing)``
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        arena: str | ArenaConfig = "default",
        n_rays: int = 15,
        fov_deg: float = 120.0,
        ray_cutoff: float = 15.0,
        frame_skip: int = 5,
        max_steps: int = 600,
        sensor_noise: bool = False,
        sensor_noise_std: float = 0.02,
        randomize_start: bool = True,
        start_mode: Optional[str] = None,
        near_wall_prob: float = 0.40,
        near_wall_dist_range: Tuple[float, float] = (0.85, 1.75),
        crash_on_wheel_contact: bool = False,
        min_speed: float = 0.35,
        stall_penalty: float = 0.10,
        timeout_penalty: float = 20.0,
        crash_penalty: float = 35.0,
        max_speed: float = 3.5,
        max_steer_rad: float = 0.6,
        tire_grip_scale: float = 1.0,
        motor_power_scale: float = 1.0,
    ) -> None:
        super().__init__()

        self.arena_config: ArenaConfig = (
            get_arena_config(arena) if isinstance(arena, str) else arena
        )
        self.n_rays = int(n_rays)
        self.fov_deg = float(fov_deg)
        self.ray_cutoff = float(ray_cutoff)
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.sensor_noise = bool(sensor_noise)
        self.sensor_noise_std = float(sensor_noise_std)

        # Spawn distribution control:
        #   - "mixed"     : near_wall_prob fraction near walls/obstacles, rest uniform random
        #   - "near_wall" : 100% close to an outer wall or obstacle (wall-escape practice)
        #   - "random"    : 100% uniform collision-free random pose across the arena
        #   - "demo"      : random collision-free pose oriented generally toward the goal
        #                   (+/-55 deg of goal direction, >= 1.2 m clearance) so the car
        #                   drives forward into its +/-60 deg sensor cone instead of
        #                   blindly reversing into an unseen obstacle behind its tail.
        #   - "fixed"     : always spawn at arena_config.start_pos / start_yaw
        if start_mode is None:
            self.start_mode = "mixed" if randomize_start else "fixed"
        else:
            valid_modes = ("mixed", "near_wall", "random", "demo", "fixed")
            if start_mode not in valid_modes:
                raise ValueError(f"Unknown start_mode '{start_mode}'. Choose from {valid_modes}")
            self.start_mode = start_mode
        self.randomize_start = self.start_mode != "fixed"
        self.near_wall_prob = float(np.clip(near_wall_prob, 0.0, 1.0))
        self.near_wall_dist_range = (
            float(near_wall_dist_range[0]),
            float(near_wall_dist_range[1]),
        )
        self.last_spawn_type: str = "fixed"

        self.crash_on_wheel_contact = bool(crash_on_wheel_contact)
        self.min_speed = float(min_speed)
        self.stall_penalty = float(stall_penalty)
        self.timeout_penalty = float(timeout_penalty)
        self.crash_penalty = float(crash_penalty)
        self.max_speed = float(max_speed)
        self.max_steer_rad = float(np.clip(max_steer_rad, 0.1, 0.6))
        self.tire_grip_scale = float(tire_grip_scale)
        self.motor_power_scale = float(motor_power_scale)

        # Build MuJoCo model & data purely in memory (headless)
        self.xml_str = build_mjcf_xml(
            arena=self.arena_config,
            n_rays=self.n_rays,
            fov_deg=self.fov_deg,
            ray_cutoff=self.ray_cutoff,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)

        # Apply optional runtime dynamics overrides (max speed, tire grip, motor torque)
        omega_max = max(40.0, self.max_speed / 0.10 + 5.0)
        self.model.actuator_ctrlrange[0] = [-omega_max, omega_max]
        self.model.actuator_ctrlrange[1] = [-omega_max, omega_max]
        if self.motor_power_scale != 1.0:
            self.model.actuator_forcerange[0] *= self.motor_power_scale
            self.model.actuator_forcerange[1] *= self.motor_power_scale
        if self.tire_grip_scale != 1.0:
            for w in ("fl_wheel_geom", "fr_wheel_geom", "rl_wheel_geom", "rr_wheel_geom"):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, w)
                self.model.geom_friction[gid, 0] *= self.tire_grip_scale

        # Cache MuJoCo IDs for fast collision, sensor, and true-state lookups
        self.chassis_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis"
        )
        self.chassis_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "chassis_geom"
        )
        self.floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )

        # Optional wheel geom IDs (only used if crash_on_wheel_contact=True)
        self.wheel_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("fl_wheel_geom", "fr_wheel_geom", "rl_wheel_geom", "rr_wheel_geom")
        }

        # Collect all wall and obstacle geom IDs for exact collision filtering
        self.hazard_geom_ids = set()
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname and (gname.startswith("wall_") or gname.startswith("obs_")):
                self.hazard_geom_ids.add(gid)

        # Cache sensor addresses (index into data.sensordata) for the n_rays rangefinders
        self.ray_sensor_addrs = np.array(
            [
                self.model.sensor_adr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"ray_{i}")
                ]
                for i in range(self.n_rays)
            ],
            dtype=np.int32,
        )

        # Cache steering & wheel joint qpos/qvel addresses for true-state telemetry
        self.fl_steer_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "fl_steer_j")
        ]
        self.fr_steer_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "fr_steer_j")
        ]
        self.rl_spin_qvel_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rl_spin")
        ]
        self.rr_spin_qvel_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rr_spin")
        ]

        # Goal coordinates
        self.goal_xy = np.array(self.arena_config.goal_pos, dtype=np.float64)
        self.goal_radius = float(self.arena_config.goal_radius)

        # Gymnasium spaces
        self.obs_dim = self.n_rays + 3
        self.act_dim = 2
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.act_dim,),
            dtype=np.float32,
        )

        # Episode state trackers
        self.step_count: int = 0
        self.prev_dist: float = 0.0
        self.prev_action: np.ndarray = np.zeros(self.act_dim, dtype=np.float32)

        # Initialize once so attributes are always valid
        self.reset()

    @property
    def dt(self) -> float:
        """Wall-clock simulation time per policy step (0.05 s at 20 Hz)."""
        return float(self.model.opt.timestep) * self.frame_skip

    def _get_chassis_pose_2d(self) -> Tuple[float, float, float]:
        """Return chassis world (x, y, yaw) from the freejoint qpos."""
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        yaw = _quat_to_yaw(self.data.qpos[3:7])
        return x, y, yaw

    def _get_dist_and_bearing(self) -> Tuple[float, float]:
        """Return Euclidean distance to goal (m) and egocentric bearing (rad)."""
        x, y, yaw = self._get_chassis_pose_2d()
        dx = float(self.goal_xy[0]) - x
        dy = float(self.goal_xy[1]) - y
        dist = math.hypot(dx, dy)
        world_angle = math.atan2(dy, dx)
        bearing = _wrap_angle(world_angle - yaw)
        return dist, bearing

    def _get_raw_rays(self) -> np.ndarray:
        """Read raw rangefinder distances (meters), replacing -1.0 (no hit) with cutoff."""
        raw = self.data.sensordata[self.ray_sensor_addrs].astype(np.float32)
        # MuJoCo reports -1.0 when a ray hits nothing within cutoff
        return np.where(raw < 0.0, self.ray_cutoff, np.minimum(raw, self.ray_cutoff))

    def _get_obs(self) -> np.ndarray:
        """Construct the partial observation vector o_t in R^(n_rays + 3).

        Notice what is intentionally OMITTED:
            - Chassis linear velocity (vx, vy, vz)
            - Chassis angular velocity / yaw rate (wx, wy, wz)
            - Current front wheel steering angles (fl_steer_j, fr_steer_j)
            - Rear/front wheel angular velocities
            - Absolute world coordinates (x, y) and surroundings outside +/-60 deg
        """
        raw_rays = self._get_raw_rays()
        norm_rays = raw_rays / self.ray_cutoff

        if self.sensor_noise and self.sensor_noise_std > 0.0:
            noise = self.np_random.normal(
                loc=0.0, scale=self.sensor_noise_std, size=norm_rays.shape
            ).astype(np.float32)
            norm_rays = np.clip(norm_rays + noise, 0.0, 1.0)

        dist, bearing = self._get_dist_and_bearing()
        norm_dist = np.float32(np.clip(dist / 30.0, 0.0, 1.0))
        sin_b = np.float32(math.sin(bearing))
        cos_b = np.float32(math.cos(bearing))

        obs = np.empty(self.obs_dim, dtype=np.float32)
        obs[: self.n_rays] = norm_rays
        obs[self.n_rays] = norm_dist
        obs[self.n_rays + 1] = sin_b
        obs[self.n_rays + 2] = cos_b
        return obs

    def get_true_state(self) -> Dict[str, Any]:
        """Return the FULL underlying Markov state s_t from MuJoCo MjData.

        This method is provided strictly for inspection, logging, and viewer
        telemetry -- it is NEVER passed to the RL policy!
        """
        x, y, yaw = self._get_chassis_pose_2d()
        z = float(self.data.qpos[2])
        vx, vy, vz = float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qvel[2])
        wx, wy, wz = float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5])

        # Project world XY velocity into car body frame (forward speed & lateral slip)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        forward_speed = vx * cos_y + vy * sin_y
        lateral_slip = -vx * sin_y + vy * cos_y
        planar_speed = math.hypot(vx, vy)

        fl_steer = float(self.data.qpos[self.fl_steer_qpos_adr])
        fr_steer = float(self.data.qpos[self.fr_steer_qpos_adr])
        rl_omega = float(self.data.qvel[self.rl_spin_qvel_adr])
        rr_omega = float(self.data.qvel[self.rr_spin_qvel_adr])

        return {
            "x": x,
            "y": y,
            "z": z,
            "yaw_rad": yaw,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "forward_speed": forward_speed,
            "lateral_slip": lateral_slip,
            "planar_speed": planar_speed,
            "yaw_rate": wz,
            "ang_vel": (wx, wy, wz),
            "fl_steer_rad": fl_steer,
            "fr_steer_rad": fr_steer,
            "rear_wheel_omega": (rl_omega, rr_omega),
            "goal_xy": (float(self.goal_xy[0]), float(self.goal_xy[1])),
            "qpos_dim": int(self.model.nq),
            "qvel_dim": int(self.model.nv),
        }

    def _check_collision(self) -> bool:
        """Check ``data.ncon`` for contacts between the chassis and any wall/obstacle.

        Also flags a crash if the chassis geom touches the floor (meaning the
        car flipped upside down).
        """
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)

            # Primary spec check: chassis contacting any wall, obstacle, or floor (flip)
            if g1 == self.chassis_geom_id:
                if g2 in self.hazard_geom_ids or g2 == self.floor_geom_id:
                    return True
            elif g2 == self.chassis_geom_id:
                if g1 in self.hazard_geom_ids or g1 == self.floor_geom_id:
                    return True

            # Optional stricter mode: wheel contacting a wall/obstacle
            if self.crash_on_wheel_contact:
                if (g1 in self.wheel_geom_ids and g2 in self.hazard_geom_ids) or (
                    g2 in self.wheel_geom_ids and g1 in self.hazard_geom_ids
                ):
                    return True
        return False

    def _is_point_safe(
        self,
        x: float,
        y: float,
        wall_margin: float,
        obs_margin: float,
        min_goal_dist: float,
    ) -> bool:
        """Check that ``(x, y)`` clears outer walls, all obstacles, and the goal zone."""
        arena = self.arena_config
        if abs(x) > arena.half_width - wall_margin or abs(y) > arena.half_height - wall_margin:
            return False
        if math.hypot(x - float(self.goal_xy[0]), y - float(self.goal_xy[1])) < min_goal_dist:
            return False
        for obs in arena.obstacles:
            if (
                abs(x - obs.x) < (obs.half_x + obs_margin)
                and abs(y - obs.y) < (obs.half_y + obs_margin)
            ):
                return False
        return True

    def _sample_uniform_start_pose(self) -> Tuple[float, float, float, str]:
        """Sample a collision-free uniform random ``(x, y, yaw)`` anywhere in the arena."""
        arena = self.arena_config
        wall_margin = 1.0
        obs_margin = 1.0
        min_goal_dist = self.goal_radius + 1.5

        x_lo, x_hi = -arena.half_width + wall_margin, arena.half_width - wall_margin
        y_lo, y_hi = -arena.half_height + wall_margin, arena.half_height - wall_margin

        for _ in range(250):
            x = float(self.np_random.uniform(x_lo, x_hi))
            y = float(self.np_random.uniform(y_lo, y_hi))
            if self._is_point_safe(x, y, wall_margin, obs_margin, min_goal_dist):
                yaw = float(self.np_random.uniform(-math.pi, math.pi))
                return x, y, yaw, "random"

        return arena.start_pos[0], arena.start_pos[1], arena.start_yaw, "fixed_fallback"

    def _sample_near_wall_pose(self) -> Tuple[float, float, float, str]:
        """Sample a recoverable spawn close to an outer wall or obstacle face.

        Heading is biased parallel-to or angled up to 45 deg *toward* the wall
        (outward_normal +/- [50 deg, 135 deg]) so the +/-60 deg laser cone sees
        the close wall immediately and the policy must learn to steer away!
        """
        arena = self.arena_config
        d_min, d_max = self.near_wall_dist_range
        # Minimum safe clearance from ANY surface (car diagonal radius ~= 0.56 m)
        min_clear = max(0.80, d_min - 0.05)
        min_goal_dist = self.goal_radius + 1.5

        # Collect all candidate wall/obstacle faces:
        # (spawn_label, face_kind, face_params, outward_normal_angle)
        hw, hh = arena.half_width, arena.half_height

        for _ in range(250):
            d = float(self.np_random.uniform(d_min, d_max))
            # 50/50 split between outer arena walls and internal obstacles (when present)
            use_obstacle = bool(arena.obstacles) and (float(self.np_random.random()) < 0.5)

            if not use_obstacle:
                wall_idx = int(self.np_random.integers(0, 4))
                if wall_idx == 0:  # North wall (y = +hh), outward normal = -Y (-pi/2)
                    x = float(self.np_random.uniform(-hw + 1.2, hw - 1.2))
                    y = hh - d
                    outward_ang = -0.5 * math.pi
                elif wall_idx == 1:  # South wall (y = -hh), outward normal = +Y (+pi/2)
                    x = float(self.np_random.uniform(-hw + 1.2, hw - 1.2))
                    y = -hh + d
                    outward_ang = 0.5 * math.pi
                elif wall_idx == 2:  # East wall (x = +hw), outward normal = -X (pi)
                    x = hw - d
                    y = float(self.np_random.uniform(-hh + 1.2, hh - 1.2))
                    outward_ang = math.pi
                else:  # West wall (x = -hw), outward normal = +X (0)
                    x = -hw + d
                    y = float(self.np_random.uniform(-hh + 1.2, hh - 1.2))
                    outward_ang = 0.0
                label = "near_outer_wall"
            else:
                obs = arena.obstacles[int(self.np_random.integers(0, len(arena.obstacles)))]
                face_idx = int(self.np_random.integers(0, 4))
                if face_idx == 0:  # +X face
                    x = obs.x + obs.half_x + d
                    y = float(self.np_random.uniform(obs.y - obs.half_y, obs.y + obs.half_y))
                    outward_ang = 0.0
                elif face_idx == 1:  # -X face
                    x = obs.x - obs.half_x - d
                    y = float(self.np_random.uniform(obs.y - obs.half_y, obs.y + obs.half_y))
                    outward_ang = math.pi
                elif face_idx == 2:  # +Y face
                    x = float(self.np_random.uniform(obs.x - obs.half_x, obs.x + obs.half_x))
                    y = obs.y + obs.half_y + d
                    outward_ang = 0.5 * math.pi
                else:  # -Y face
                    x = float(self.np_random.uniform(obs.x - obs.half_x, obs.x + obs.half_x))
                    y = obs.y - obs.half_y - d
                    outward_ang = -0.5 * math.pi
                label = "near_obstacle"

            if not self._is_point_safe(x, y, min_clear, min_clear, min_goal_dist):
                continue

            # Angle the car parallel or glancingly toward the wall (+/- 50..135 deg
            # from the outward normal) so steering away is actively required.
            sign = 1.0 if float(self.np_random.random()) < 0.5 else -1.0
            offset = float(self.np_random.uniform(math.radians(50.0), math.radians(135.0)))
            yaw = _wrap_angle(outward_ang + sign * offset)
            return x, y, yaw, label

        return self._sample_uniform_start_pose()

    def _sample_demo_start_pose(self) -> Tuple[float, float, float, str]:
        """Sample a fair, forward-facing random demo pose across the arena.

        Guarantees:
            - >= 1.2 m clearance from all outer walls and obstacles
            - >= max(3.5, goal_radius + 2.0) m away from the goal
            - Heading oriented within +/-55 deg of the goal direction so the car
              drives forward into its +/-60 deg laser cone (and never starts
              facing away from an unseen obstacle right behind its rear bumper).
        """
        arena = self.arena_config
        wall_margin = 1.2
        obs_margin = 1.2
        min_goal_dist = max(3.5, self.goal_radius + 2.0)
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])

        x_lo, x_hi = -arena.half_width + wall_margin, arena.half_width - wall_margin
        y_lo, y_hi = -arena.half_height + wall_margin, arena.half_height - wall_margin

        for _ in range(250):
            x = float(self.np_random.uniform(x_lo, x_hi))
            y = float(self.np_random.uniform(y_lo, y_hi))
            if not self._is_point_safe(x, y, wall_margin, obs_margin, min_goal_dist):
                continue

            goal_angle = math.atan2(gy - y, gx - x)
            yaw_jitter = float(self.np_random.uniform(math.radians(-55.0), math.radians(55.0)))
            yaw = _wrap_angle(goal_angle + yaw_jitter)
            return x, y, yaw, "demo_forward"

        return arena.start_pos[0], arena.start_pos[1], arena.start_yaw, "fixed_fallback"

    def _sample_start_pose(self) -> Tuple[float, float, float, str]:
        """Dispatch starting pose sampling according to ``self.start_mode``."""
        arena = self.arena_config
        if self.start_mode == "fixed":
            return arena.start_pos[0], arena.start_pos[1], arena.start_yaw, "fixed"
        if self.start_mode == "demo":
            return self._sample_demo_start_pose()
        if self.start_mode == "random":
            return self._sample_uniform_start_pose()
        if self.start_mode == "near_wall":
            return self._sample_near_wall_pose()
        # "mixed": spawn near walls/obstacles with probability self.near_wall_prob
        if float(self.np_random.random()) < self.near_wall_prob:
            return self._sample_near_wall_pose()
        return self._sample_uniform_start_pose()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        sx, sy, yaw, spawn_type = self._sample_start_pose()
        self.last_spawn_type = spawn_type
        if self.start_mode != "fixed":
            self.data.qpos[0] = sx
            self.data.qpos[1] = sy
            self.data.qpos[3] = math.cos(0.5 * yaw)
            self.data.qpos[4] = 0.0
            self.data.qpos[5] = 0.0
            self.data.qpos[6] = math.sin(0.5 * yaw)

        # Compute forward kinematics & initial sensor readings
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.prev_dist, _ = self._get_dist_and_bearing()

        obs = self._get_obs()
        info = {
            "crashed": False,
            "reached_goal": False,
            "dist_to_goal": self.prev_dist,
            "step_count": self.step_count,
            "spawn_type": spawn_type,
            "true_state": self.get_true_state(),
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(self.act_dim)
        act_clipped = np.clip(act, -1.0, 1.0)

        # Map normalized action [-1, 1]^2 to physical actuator commands
        # Wheel radius = 0.10 m -> omega_cmd = throttle * (max_speed / 0.10)
        drive_cmd = float(act_clipped[0]) * (self.max_speed / 0.10)
        steer_cmd = float(act_clipped[1]) * self.max_steer_rad

        # Actuator order defined in assets.py: [rl_drive, rr_drive, fl_steer, fr_steer]
        self.data.ctrl[0] = drive_cmd
        self.data.ctrl[1] = drive_cmd
        self.data.ctrl[2] = steer_cmd
        self.data.ctrl[3] = steer_cmd

        # Step physics for frame_skip substeps (5 x 0.01s = 0.05s = 20 Hz),
        # checking collisions on every substep so fast impacts are never missed.
        crashed = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if self._check_collision():
                crashed = True
                break

        # CRITICAL: mj_step() evaluates sensors BEFORE the final position
        # integration, leaving data.sensordata and site_xpos 1 substep stale
        # relative to data.qpos (causing multi-meter ray jumps near obstacle
        # edges while turning). Re-run kinematics + position sensors so every
        # rangefinder reading matches the exact post-step car pose!
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_sensorPos(self.model, self.data)

        self.step_count += 1
        curr_dist, _ = self._get_dist_and_bearing()
        reached_goal = (not crashed) and (curr_dist < self.goal_radius)
        terminated = bool(crashed or reached_goal)
        truncated = bool((not terminated) and (self.step_count >= self.max_steps))

        true_state = self.get_true_state()
        raw_rays = self._get_raw_rays()
        min_ray_m = float(np.min(raw_rays))

        # Reward shaping: dense goal progress + clearance + anti-stall + terminal
        progress_reward = 3.0 * (self.prev_dist - curr_dist)
        time_penalty = -0.02
        smoothness_penalty = -0.005 * float(np.sum((act_clipped - self.prev_action) ** 2))

        # Smooth obstacle-proximity shaping within 1.2 m gives continuous steering
        # feedback BEFORE hitting a wall instead of only learning from crashes.
        clearance_penalty = 0.0
        if min_ray_m < 1.2:
            clearance_penalty = -0.08 * (1.0 - min_ray_m / 1.2)

        # Penalize stalling / braking to a stop after a 5-step launch grace window
        # (prevents the risk-averse "park forever" local optimum).
        low_speed_penalty = 0.0
        if (
            self.stall_penalty > 0.0
            and self.step_count > 5
            and not terminated
            and true_state["forward_speed"] < self.min_speed
        ):
            low_speed_penalty = -self.stall_penalty

        terminal_reward = 0.0
        if crashed:
            terminal_reward = -self.crash_penalty
        elif reached_goal:
            terminal_reward = 100.0
        elif truncated and self.timeout_penalty > 0.0:
            terminal_reward = -self.timeout_penalty

        reward = float(
            progress_reward
            + time_penalty
            + smoothness_penalty
            + clearance_penalty
            + low_speed_penalty
            + terminal_reward
        )

        self.prev_dist = curr_dist
        self.prev_action = act_clipped.copy()

        obs = self._get_obs()
        info = {
            "crashed": crashed,
            "reached_goal": reached_goal,
            "dist_to_goal": curr_dist,
            "step_count": self.step_count,
            "true_state": true_state,
        }
        return obs, reward, terminated, truncated, info
