"""Registers PyFlyt environments into Gymnasium."""

from gymnasium.envs.registration import register

from PyFlyt.gym_envs.utils.flatten_waypoint_env import FlattenWaypointEnv

register(
    id="PyFlyt/QuadX-Obstacle-Waypoints-v0",
    entry_point="PyFlyt.gym_envs.quadx_envs.quadx_obstacle_waypoints_env:QuadXObstacleWaypointsEnv",
)
