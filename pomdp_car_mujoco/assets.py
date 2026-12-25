"""Procedural MJCF XML generator for the 4-wheel POMDP autonomous car arena.

Design Notes (for learning & future extension)
----------------------------------------------
1. Angle units:
   We explicitly set ``<compiler angle="radian"/>`` so all joint limits
   (like front steering ``range="-0.6 0.6"`` rad ~= +/-34.4 deg) are in radians.
2. Physics:
   ``timestep="0.01"``, ``integrator="RK4"``, ``gravity="0 0 -9.81"``.
   With ``frame_skip=5`` in ``env.py``, each policy step is 0.05 s (20 Hz).
3. Vehicle geometry & actuators:
   - Rear-wheel drive (velocity servos ``kv=4.0``, ``ctrlrange="-40 40"``)
   - Front-wheel Ackermann-style dual steering hinges (position servos
     ``kp=25.0``, ``range="-0.6 0.6"`` rad)
   - Explicit ``<contact><exclude/>`` pairs prevent wheel/knuckle self-contact
     with the chassis during sharp turns.
4. Rangefinder cone (+/-60 deg, 120 deg total FOV):
   - MuJoCo ``<rangefinder>`` sensors cast rays along their attached site's
     local ``+Z`` axis. We orient each site via ``zaxis="cos(a) sin(a) 0"``.
   - All sensor sites sit at the front bumper (``x = +0.46``, just outside the
     chassis half-length ``0.45``) so rays never hit the car's own body.
5. Goal marker ray-transparency:
   - In MuJoCo, ``<rangefinder>`` rays intersect standard ``<geom>`` volumes
     even when ``contype="0" conaffinity="0"`` is set.
   - To satisfy both zero collisions AND zero ray blocking, the goal cylinder
     geom is placed flat on the floor (``z in [0, 0.01]``, well below the
     horizontal rays at ``z ~= 0.20``) with ``contype="0" conaffinity="0"``,
     paired with a translucent vertical ``<site>`` beacon (MuJoCo rangefinders
     never hit sites).
6. Future-ready hooks:
   - Swap or randomize obstacle layouts and start/goal poses via ``ArenaConfig``.
   - Phase 2 multi-car setups can replicate the car XML block with prefixes
     while keeping observations strictly egocentric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ObstacleSpec:
    """Axis-aligned static box obstacle in the arena.

    Attributes:
        name: Unique MuJoCo geom name (prefixed with ``obs_`` recommended).
        x: World X center coordinate (meters).
        y: World Y center coordinate (meters).
        half_x: Half-extent along X (meters). Full X width is ``2 * half_x``.
        half_y: Half-extent along Y (meters). Full Y width is ``2 * half_y``.
        half_z: Half-height along Z (meters). Default 0.5 -> 1.0 m tall wall.
        rgba: Visual RGBA color tuple in [0, 1].
    """

    name: str
    x: float
    y: float
    half_x: float
    half_y: float
    half_z: float = 0.50
    rgba: Tuple[float, float, float, float] = (0.78, 0.30, 0.22, 1.0)


@dataclass(frozen=True)
class ArenaConfig:
    """Complete geometric layout of an arena (outer walls, obstacles, start, goal).

    Attributes:
        name: Human-readable preset name.
        half_width: Half-size of playable interior along X (meters).
        half_height: Half-size of playable interior along Y (meters).
        start_pos: Initial chassis (x, y) position in world coordinates.
        start_yaw: Initial chassis heading angle in radians (0 = +X).
        goal_pos: Target goal (x, y) position in world coordinates.
        goal_radius: Distance threshold (and visual pad radius) for goal success.
        obstacles: List of static internal box obstacles.
    """

    name: str
    half_width: float = 10.0
    half_height: float = 10.0
    start_pos: Tuple[float, float] = (-7.5, -4.5)
    start_yaw: float = 0.0
    goal_pos: Tuple[float, float] = (7.5, 4.5)
    goal_radius: float = 1.3
    obstacles: List[ObstacleSpec] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Predefined Phase-1 Arena Presets (easily swappable for curriculum / tests)
# ---------------------------------------------------------------------------

ARENA_PRESETS: Dict[str, ArenaConfig] = {
    # Phase 1 default: 16 m x 11 m S-turn obstacle arena.
    # - obs_1 and obs_2 stagger across the center line from start (-6.5, 0.0)
    #   to goal (6.5, 0.0), so driving straight ALWAYS crashes and solving
    #   requires two clean obstacle-avoidance turns around blind corners.
    # - Neither obstacle forms an inescapable dead-end pocket against the outer
    #   walls, so PPO exploration reliably discovers the +100 goal early while
    #   all +/-60 deg lasers continuously hit nearby walls and obstacles.
    "default": ArenaConfig(
        name="default",
        half_width=8.0,
        half_height=5.5,
        start_pos=(-6.5, 0.0),
        start_yaw=0.0,
        goal_pos=(6.5, 0.0),
        goal_radius=1.3,
        obstacles=[
            ObstacleSpec(name="obs_1", x=-2.0, y=-1.2, half_x=0.45, half_y=2.0),
            ObstacleSpec(name="obs_2", x=2.2, y=1.4, half_x=0.45, half_y=2.0),
        ],
    ),
    # Harder tight S-turn chicane with full wall-anchored baffles
    "chicane": ArenaConfig(
        name="chicane",
        half_width=8.0,
        half_height=5.5,
        start_pos=(-6.5, -2.0),
        start_yaw=0.0,
        goal_pos=(6.5, 0.0),
        goal_radius=1.3,
        obstacles=[
            ObstacleSpec(name="obs_1", x=-2.2, y=-2.45, half_x=0.45, half_y=3.05),
            ObstacleSpec(name="obs_2", x=2.2, y=2.45, half_x=0.45, half_y=3.05),
        ],
    ),
    # Open arena (outer walls only) useful for verifying basic driving dynamics
    # or curriculum warm-starting.
    "open": ArenaConfig(
        name="open",
        half_width=8.0,
        half_height=5.5,
        start_pos=(-6.0, -2.0),
        start_yaw=0.0,
        goal_pos=(6.0, 2.0),
        goal_radius=1.3,
        obstacles=[],
    ),
}


def get_arena_config(name: str = "default") -> ArenaConfig:
    """Look up a built-in ``ArenaConfig`` by preset name."""
    if name not in ARENA_PRESETS:
        available = ", ".join(sorted(ARENA_PRESETS.keys()))
        raise ValueError(f"Unknown arena preset '{name}'. Available: {available}")
    return ARENA_PRESETS[name]


def _yaw_to_quat(yaw_rad: float) -> Tuple[float, float, float, float]:
    """Convert a Z-axis yaw angle (radians) to a MuJoCo (w, x, y, z) quaternion."""
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def build_mjcf_xml(
    arena: ArenaConfig | None = None,
    n_rays: int = 15,
    fov_deg: float = 120.0,
    ray_cutoff: float = 15.0,
    chassis_start_z: float = 0.16,
) -> str:
    """Procedurally generate the complete MuJoCo MJCF XML string.

    Args:
        arena: Arena layout specifying walls, obstacles, start, and goal.
            Defaults to the ``"default"`` Phase-1 obstacle arena.
        n_rays: Number of forward-facing rangefinder rays evenly spaced across
            ``[-fov_deg/2, +fov_deg/2]``. Default: 15.
        fov_deg: Total horizontal field of view in degrees. Default: 120.0
            (i.e. +/-60 degrees around the chassis +X axis).
        ray_cutoff: Maximum rangefinder distance in meters. Default: 15.0.
        chassis_start_z: Initial Z height of chassis center so wheels rest
            flush on ``z = 0`` (wheel offset -0.06, radius 0.10 -> 0.16 m).

    Returns:
        A valid MJCF XML string ready for ``mujoco.MjModel.from_xml_string``.
    """
    if arena is None:
        arena = ARENA_PRESETS["default"]
    if n_rays < 1:
        raise ValueError(f"n_rays must be >= 1, got {n_rays}")

    # ------------------------------------------------------------------
    # 1. Outer Boundary Walls (4 static box geoms enclosing the arena)
    # ------------------------------------------------------------------
    hw = arena.half_width
    hh = arena.half_height
    wall_half_t = 0.25  # Wall half-thickness (0.5 m thick walls)
    wall_half_z = 0.50  # Wall half-height (1.0 m tall walls)

    wall_lines = [
        (
            f'    <geom name="wall_north" type="box" '
            f'pos="0 {hh + wall_half_t:.3f} {wall_half_z:.3f}" '
            f'size="{hw + 2 * wall_half_t:.3f} {wall_half_t:.3f} {wall_half_z:.3f}" '
            f'rgba="0.28 0.32 0.38 1" friction="0.8 0.005 0.0001"/>'
        ),
        (
            f'    <geom name="wall_south" type="box" '
            f'pos="0 {-(hh + wall_half_t):.3f} {wall_half_z:.3f}" '
            f'size="{hw + 2 * wall_half_t:.3f} {wall_half_t:.3f} {wall_half_z:.3f}" '
            f'rgba="0.28 0.32 0.38 1" friction="0.8 0.005 0.0001"/>'
        ),
        (
            f'    <geom name="wall_east" type="box" '
            f'pos="{hw + wall_half_t:.3f} 0 {wall_half_z:.3f}" '
            f'size="{wall_half_t:.3f} {hh:.3f} {wall_half_z:.3f}" '
            f'rgba="0.28 0.32 0.38 1" friction="0.8 0.005 0.0001"/>'
        ),
        (
            f'    <geom name="wall_west" type="box" '
            f'pos="{-(hw + wall_half_t):.3f} 0 {wall_half_z:.3f}" '
            f'size="{wall_half_t:.3f} {hh:.3f} {wall_half_z:.3f}" '
            f'rgba="0.28 0.32 0.38 1" friction="0.8 0.005 0.0001"/>'
        ),
    ]

    # ------------------------------------------------------------------
    # 2. Internal Static Box Obstacles
    # ------------------------------------------------------------------
    obstacle_lines: List[str] = []
    for obs in arena.obstacles:
        r, g, b, a = obs.rgba
        obstacle_lines.append(
            f'    <geom name="{obs.name}" type="box" '
            f'pos="{obs.x:.3f} {obs.y:.3f} {obs.half_z:.3f}" '
            f'size="{obs.half_x:.3f} {obs.half_y:.3f} {obs.half_z:.3f}" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" friction="0.8 0.005 0.0001"/>'
        )

    # ------------------------------------------------------------------
    # 3. Goal Marker (Zero-collision AND ray-transparent)
    # ------------------------------------------------------------------
    # The cylinder geom has contype="0" conaffinity="0" and sits flat on the
    # floor (z in [0, 0.01]) so horizontal rangefinder rays at z ~= 0.20 pass
    # straight over it. The translucent beacon is a <site>, which rangefinders
    # automatically ignore.
    gx, gy = arena.goal_pos
    goal_lines = [
        (
            f'    <geom name="goal_pad" type="cylinder" '
            f'pos="{gx:.3f} {gy:.3f} 0.005" '
            f'size="{arena.goal_radius:.3f} 0.005" '
            f'contype="0" conaffinity="0" rgba="0.12 0.85 0.32 0.45"/>'
        ),
        (
            f'    <site name="goal_beacon" type="cylinder" '
            f'pos="{gx:.3f} {gy:.3f} 0.55" '
            f'size="0.14 0.55" rgba="0.15 0.95 0.35 0.35"/>'
        ),
    ]

    # ------------------------------------------------------------------
    # 4. POMDP Rangefinder Sites & Sensors (+/- 60 deg around chassis +X)
    # ------------------------------------------------------------------
    half_fov_rad = math.radians(0.5 * fov_deg)
    if n_rays == 1:
        ray_angles = [0.0]
    else:
        ray_angles = [
            -half_fov_rad + i * (2.0 * half_fov_rad) / (n_rays - 1)
            for i in range(n_rays)
        ]

    # Sensor sites sit at the front bumper (x = +0.46 > chassis half_x = 0.45)
    # at local z = +0.04 (world z ~= 0.20 m) so rays clear the car body & floor.
    ray_site_lines: List[str] = []
    ray_sensor_lines: List[str] = []
    for idx, angle_rad in enumerate(ray_angles):
        zx = math.cos(angle_rad)
        zy = math.sin(angle_rad)
        ray_site_lines.append(
            f'      <site name="ray_site_{idx}" pos="0.46 0.0 0.04" '
            f'zaxis="{zx:.6f} {zy:.6f} 0.0" size="0.012" rgba="1.0 0.85 0.1 0.8"/>'
        )
        ray_sensor_lines.append(
            f'    <rangefinder name="ray_{idx}" site="ray_site_{idx}" '
            f'cutoff="{ray_cutoff:.3f}"/>'
        )

    # ------------------------------------------------------------------
    # 5. Initial Chassis Pose
    # ------------------------------------------------------------------
    sx, sy = arena.start_pos
    qw, qx, qy, qz = _yaw_to_quat(arena.start_yaw)

    # Cylinder wheel rotation: 90 deg about X maps cylinder axis from Z to Y.
    # Using a unit quaternion avoids any ambiguity with angle units.
    wheel_quat = "0.7071068 0.7071068 0 0"

    walls_xml = "\n".join(wall_lines)
    obstacles_xml = "\n".join(obstacle_lines)
    goal_xml = "\n".join(goal_lines)
    ray_sites_xml = "\n".join(ray_site_lines)
    ray_sensors_xml = "\n".join(ray_sensor_lines)

    xml = f"""<mujoco model="pomdp_car_{arena.name}">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>

  <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.45 0.45 0.48" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2"/>
    <map znear="0.05" zfar="100.0"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.88 0.90" rgb2="0.78 0.81 0.84"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="12 12" reflectance="0.08"/>
  </asset>

  <worldbody>
    <light name="sun" pos="0 0 18" dir="0 0 -1" directional="true"
           diffuse="0.85 0.85 0.85" specular="0.15 0.15 0.15"/>

    <!-- Ground plane -->
    <geom name="floor" type="plane" pos="0 0 0"
          size="{hw + 4.0:.1f} {hh + 4.0:.1f} 0.1"
          material="floor_mat" friction="1.1 0.005 0.0001"/>

    <!-- Outer Arena Walls -->
{walls_xml}

    <!-- Static Internal Obstacles -->
{obstacles_xml}

    <!-- Goal Marker (Non-colliding & Ray-transparent) -->
{goal_xml}

    <!-- 4-Wheel Rear-Drive, Front-Steering Autonomous Car -->
    <body name="chassis" pos="{sx:.3f} {sy:.3f} {chassis_start_z:.3f}"
          quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">
      <freejoint name="chassis_free"/>

      <!-- Main collision & inertial body (size = half-extents: 0.90 x 0.48 x 0.18 m) -->
      <geom name="chassis_geom" type="box" size="0.45 0.24 0.09"
            mass="12.0" rgba="0.14 0.46 0.86 1.0" friction="0.5 0.005 0.0001"/>

      <!-- Visual-only cabin & nose indicator sites (zero mass, zero collision, ray-transparent) -->
      <site name="car_cabin" type="box" pos="-0.06 0.0 0.11" size="0.20 0.18 0.045"
            rgba="0.10 0.22 0.36 0.9"/>
      <site name="car_nose_stripe" type="box" pos="0.34 0.0 0.095" size="0.08 0.18 0.01"
            rgba="0.98 0.82 0.18 1.0"/>

      <!-- Front-facing +/-60 deg rangefinder sites -->
{ray_sites_xml}

      <!-- Front-Left Steering Knuckle + Wheel -->
      <body name="fl_knuckle" pos="0.32 0.29 -0.06">
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.005 0.005 0.005"/>
        <joint name="fl_steer_j" type="hinge" axis="0 0 1"
               limited="true" range="-0.6 0.6" damping="2.0" armature="0.05"/>
        <body name="fl_wheel" pos="0 0 0">
          <joint name="fl_spin" type="hinge" axis="0 1 0" damping="0.05" armature="0.02"/>
          <geom name="fl_wheel_geom" type="cylinder" size="0.10 0.038"
                quat="{wheel_quat}" mass="0.8"
                friction="1.25 0.005 0.0001" rgba="0.15 0.16 0.18 1.0"/>
        </body>
      </body>

      <!-- Front-Right Steering Knuckle + Wheel -->
      <body name="fr_knuckle" pos="0.32 -0.29 -0.06">
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.005 0.005 0.005"/>
        <joint name="fr_steer_j" type="hinge" axis="0 0 1"
               limited="true" range="-0.6 0.6" damping="2.0" armature="0.05"/>
        <body name="fr_wheel" pos="0 0 0">
          <joint name="fr_spin" type="hinge" axis="0 1 0" damping="0.05" armature="0.02"/>
          <geom name="fr_wheel_geom" type="cylinder" size="0.10 0.038"
                quat="{wheel_quat}" mass="0.8"
                friction="1.25 0.005 0.0001" rgba="0.15 0.16 0.18 1.0"/>
        </body>
      </body>

      <!-- Rear-Left Driven Wheel -->
      <body name="rl_wheel" pos="-0.32 0.29 -0.06">
        <joint name="rl_spin" type="hinge" axis="0 1 0" damping="0.05" armature="0.08"/>
        <geom name="rl_wheel_geom" type="cylinder" size="0.10 0.042"
              quat="{wheel_quat}" mass="1.0"
              friction="1.35 0.005 0.0001" rgba="0.12 0.13 0.15 1.0"/>
      </body>

      <!-- Rear-Right Driven Wheel -->
      <body name="rr_wheel" pos="-0.32 -0.29 -0.06">
        <joint name="rr_spin" type="hinge" axis="0 1 0" damping="0.05" armature="0.08"/>
        <geom name="rr_wheel_geom" type="cylinder" size="0.10 0.042"
              quat="{wheel_quat}" mass="1.0"
              friction="1.35 0.005 0.0001" rgba="0.12 0.13 0.15 1.0"/>
      </body>
    </body>
  </worldbody>

  <!-- Prevent internal self-contacts between chassis and wheel/knuckle assemblies -->
  <contact>
    <exclude body1="chassis" body2="fl_knuckle"/>
    <exclude body1="chassis" body2="fr_knuckle"/>
    <exclude body1="chassis" body2="fl_wheel"/>
    <exclude body1="chassis" body2="fr_wheel"/>
    <exclude body1="chassis" body2="rl_wheel"/>
    <exclude body1="chassis" body2="rr_wheel"/>
  </contact>

  <!-- Actuators: [0]=rl_drive, [1]=rr_drive, [2]=fl_steer, [3]=fr_steer -->
  <actuator>
    <velocity name="rl_drive" joint="rl_spin" kv="4.0" ctrlrange="-40 40" forcerange="-8 8"/>
    <velocity name="rr_drive" joint="rr_spin" kv="4.0" ctrlrange="-40 40" forcerange="-8 8"/>
    <position name="fl_steer" joint="fl_steer_j" kp="25.0" ctrlrange="-0.6 0.6"/>
    <position name="fr_steer" joint="fr_steer_j" kp="25.0" ctrlrange="-0.6 0.6"/>
  </actuator>

  <sensor>
{ray_sensors_xml}
  </sensor>
</mujoco>
"""
    return xml
