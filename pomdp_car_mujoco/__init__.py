"""POMDP Autonomous Car Navigation with MuJoCo and Causal Transformer-PPO.

This package implements a pure-software, from-scratch Reinforcement Learning
demo where a simulated 4-wheel car navigates an obstacle arena under partial
observability:
    - True state s_t (in MuJoCo MjData): full 3D pose, velocities, steering
      angles, wheel spin speeds, and static obstacle/goal map.
    - Agent observation o_t: only 15 forward-facing rangefinder rays (+/-60 deg)
      and egocentric goal cues (distance, sin/cos bearing). Velocities and
      steering angles are intentionally omitted so a Causal Transformer must
      infer them from interaction history.
"""

from .assets import ARENA_PRESETS, ArenaConfig, ObstacleSpec, build_mjcf_xml
from .env import MuJoCoCarPOMDP
from .race_assets import RACE_TRACK_PRESETS, RaceTrackConfig, TrackGeometry, build_race_mjcf_xml
from .race_env import MuJoCoRacePOMDP

__all__ = [
    "ARENA_PRESETS",
    "ArenaConfig",
    "ObstacleSpec",
    "build_mjcf_xml",
    "MuJoCoCarPOMDP",
    "RACE_TRACK_PRESETS",
    "RaceTrackConfig",
    "TrackGeometry",
    "build_race_mjcf_xml",
    "MuJoCoRacePOMDP",
]
