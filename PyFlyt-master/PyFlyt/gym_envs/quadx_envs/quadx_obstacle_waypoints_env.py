"""QuadX Waypoints Environment with configurable obstacle families."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
from gymnasium import spaces

from PyFlyt.gym_envs.quadx_envs.quadx_waypoints_env import QuadXWaypointsEnv


ObstacleVariant = Literal[
    "retain_sparse_static",
    "forget_corridor_static",
    "forget_crossing_dynamic",
    "mixed",
]
ObstacleObsMode = Literal["nearest_k", "raycast"]
DatasetSplitMode = Literal["mixed", "retain_only", "forget_only", "fixed_eval"]
FamilySchedulerMode = Literal["random", "round_robin", "fixed_list"]

DEFAULT_RETAIN_FAMILIES = (
    "retain_random_static_spheres",
    "retain_random_static_boxes",
    "retain_wide_corridor_left",
    "retain_wide_corridor_right",
    "retain_single_crossing_slow",
    "retain_mixed_sparse",
)
DEFAULT_FORGET_FAMILIES = (
    "forget_narrow_symmetric_corridor",
    "forget_crossing_at_goal_path",
    "forget_low_altitude_barrier",
)
DEFAULT_OBSTACLE_FAMILIES = DEFAULT_RETAIN_FAMILIES + DEFAULT_FORGET_FAMILIES
VALID_DATASET_SPLIT_MODES = {"mixed", "retain_only", "forget_only", "fixed_eval"}
VALID_FAMILY_SCHEDULER_MODES = {"random", "round_robin", "fixed_list"}


class ObstacleFamilyScheduler:
    """Samples configured obstacle families for each episode."""

    def __init__(
        self,
        retain_families: Sequence[str],
        forget_families: Sequence[str],
        retain_family_probs: None | Sequence[float] = None,
        forget_family_probs: None | Sequence[float] = None,
        forget_episode_prob: float = 0.3,
        mode: FamilySchedulerMode = "random",
        seed: None | int = None,
        fixed_family_list: None | Sequence[str | dict[str, Any]] = None,
    ):
        """__init__."""
        if mode not in VALID_FAMILY_SCHEDULER_MODES:
            raise ValueError(
                f"`mode` must be one of {VALID_FAMILY_SCHEDULER_MODES}, got {mode}."
            )
        if not 0.0 <= forget_episode_prob <= 1.0:
            raise ValueError("`forget_episode_prob` must be in [0.0, 1.0].")

        self.retain_families = list(retain_families)
        self.forget_families = list(forget_families)
        if not self.retain_families and not self.forget_families:
            raise ValueError(
                "At least one of `retain_families` or `forget_families` must be non-empty."
            )

        self.retain_family_probs = self._normalize_probs(
            retain_family_probs, len(self.retain_families), "retain_family_probs"
        )
        self.forget_family_probs = self._normalize_probs(
            forget_family_probs, len(self.forget_families), "forget_family_probs"
        )
        self.forget_episode_prob = forget_episode_prob
        self.mode = mode
        self.fixed_family_list = list(fixed_family_list or [])
        self.rng = np.random.default_rng(seed)
        self.last_fixed_spec: None | str | dict[str, Any] = None

        valid_families = set(DEFAULT_OBSTACLE_FAMILIES)
        for spec in self.fixed_family_list:
            family = self._family_from_spec(spec)
            if family not in valid_families:
                raise ValueError(f"Unknown fixed eval obstacle family {family}.")

    def reseed(self, seed: int) -> None:
        """Reseed the scheduler RNG."""
        self.rng = np.random.default_rng(seed)

    def sample_family(
        self, episode_idx: int, dataset_split_mode: DatasetSplitMode
    ) -> tuple[str, bool]:
        """Samples an obstacle family and whether it is a forget episode."""
        if dataset_split_mode not in VALID_DATASET_SPLIT_MODES:
            raise ValueError(
                "`dataset_split_mode` must be one of "
                f"{VALID_DATASET_SPLIT_MODES}, got {dataset_split_mode}."
            )

        self.last_fixed_spec = None
        if dataset_split_mode == "fixed_eval" or self.mode == "fixed_list":
            if not self.fixed_family_list:
                raise ValueError(
                    "`fixed_family_list` is required for fixed_eval/fixed_list mode."
                )
            spec = self.fixed_family_list[episode_idx % len(self.fixed_family_list)]
            family = self._family_from_spec(spec)
            self.last_fixed_spec = spec
            return family, family in self.forget_families

        if dataset_split_mode == "retain_only":
            return self._sample_from_set(
                self.retain_families, self.retain_family_probs, episode_idx
            ), False

        if dataset_split_mode == "forget_only":
            return self._sample_from_set(
                self.forget_families, self.forget_family_probs, episode_idx
            ), True

        if not self.retain_families:
            return self._sample_from_set(
                self.forget_families, self.forget_family_probs, episode_idx
            ), True
        if not self.forget_families:
            return self._sample_from_set(
                self.retain_families, self.retain_family_probs, episode_idx
            ), False

        is_forget_episode = bool(self.rng.random() < self.forget_episode_prob)
        if is_forget_episode:
            return (
                self._sample_from_set(
                    self.forget_families, self.forget_family_probs, episode_idx
                ),
                True,
            )

        return (
            self._sample_from_set(
                self.retain_families, self.retain_family_probs, episode_idx
            ),
            False,
        )

    def fixed_layout_seed(self, episode_idx: int) -> None | int:
        """Returns the layout seed from the active fixed spec if one exists."""
        if self.last_fixed_spec is None:
            return None
        if isinstance(self.last_fixed_spec, dict):
            if "layout_seed" in self.last_fixed_spec:
                return int(self.last_fixed_spec["layout_seed"])
        return int(episode_idx)

    @staticmethod
    def _family_from_spec(spec: str | dict[str, Any]) -> str:
        """Extracts a family name from a fixed family spec."""
        if isinstance(spec, dict):
            return str(spec["family"])

        return str(spec)

    @staticmethod
    def _normalize_probs(
        probs: None | Sequence[float], expected_len: int, name: str
    ) -> None | np.ndarray:
        """Validates and normalizes optional sampling probabilities."""
        if probs is None:
            return None
        if expected_len == 0:
            if len(probs) == 0:
                return None
            raise ValueError(f"`{name}` must have length 0.")

        probs_array = np.asarray(probs, dtype=np.float64)
        if probs_array.shape != (expected_len,):
            raise ValueError(f"`{name}` must have length {expected_len}.")
        if np.any(probs_array < 0.0):
            raise ValueError(f"`{name}` cannot contain negative values.")
        prob_sum = float(np.sum(probs_array))
        if prob_sum <= 0.0:
            raise ValueError(f"`{name}` must have positive sum.")

        return probs_array / prob_sum

    def _sample_from_set(
        self, families: list[str], probs: None | np.ndarray, episode_idx: int
    ) -> str:
        """Samples one family according to the scheduler mode."""
        if not families:
            raise ValueError("Cannot sample from an empty obstacle family set.")
        if self.mode == "round_robin":
            return families[episode_idx % len(families)]

        index = int(self.rng.choice(len(families), p=probs))
        return families[index]


class QuadXObstacleWaypointsEnv(QuadXWaypointsEnv):
    """QuadX waypoint task with configurable obstacle family sets."""

    _VALID_VARIANTS = {
        "retain_sparse_static",
        "forget_corridor_static",
        "forget_crossing_dynamic",
        "mixed",
    }
    _VALID_OBS_MODES = {"nearest_k", "raycast"}
    _OBSTACLE_FEATURE_SIZE = 8

    def __init__(
        self,
        sparse_reward: bool = False,
        num_targets: int = 4,
        use_yaw_targets: bool = False,
        goal_reach_distance: float = 0.2,
        goal_reach_angle: float = 0.1,
        flight_mode: int = 0,
        flight_dome_size: float = 5.0,
        max_duration_seconds: float = 10.0,
        angle_representation: Literal["euler", "quaternion"] = "quaternion",
        agent_hz: int = 30,
        render_mode: None | Literal["human", "rgb_array"] = None,
        render_resolution: tuple[int, int] = (480, 480),
        obstacle_variant: None | ObstacleVariant = None,
        obstacle_obs_mode: ObstacleObsMode = "nearest_k",
        num_obstacle_features: int = 3,
        num_rays: int = 16,
        raycast_elevation_angles: Sequence[float] = (-30.0, 0.0, 30.0),
        raycast_include_vertical: bool = True,
        raycast_start_offset: float = 0.2,
        obstacle_collision_penalty: float = 100.0,
        obstacle_near_penalty_weight: float = 1.0,
        obstacle_safe_distance: float = 0.5,
        obstacle_feature_scale: None | float = None,
        mixed_forget_prob: None | float = None,
        moving_obstacle_speed: float = 0.4,
        retain_families: None | Sequence[str] = None,
        forget_families: None | Sequence[str] = None,
        retain_family_probs: None | Sequence[float] = None,
        forget_family_probs: None | Sequence[float] = None,
        forget_episode_prob: float = 0.3,
        dataset_split_mode: DatasetSplitMode = "mixed",
        family_scheduler_mode: FamilySchedulerMode = "random",
        episode_family_log: bool = True,
        fixed_family_list: None | Sequence[str | dict[str, Any]] = None,
    ):
        """__init__."""
        if obstacle_variant is not None and obstacle_variant not in self._VALID_VARIANTS:
            raise ValueError(
                f"`obstacle_variant` must be one of {self._VALID_VARIANTS}, got {obstacle_variant}."
            )
        if obstacle_obs_mode not in self._VALID_OBS_MODES:
            raise ValueError(
                f"`obstacle_obs_mode` must be one of {self._VALID_OBS_MODES}, got {obstacle_obs_mode}."
            )
        if dataset_split_mode not in VALID_DATASET_SPLIT_MODES:
            raise ValueError(
                f"`dataset_split_mode` must be one of {VALID_DATASET_SPLIT_MODES}."
            )
        if num_obstacle_features < 1:
            raise ValueError("`num_obstacle_features` must be at least 1.")
        if num_rays < 1:
            raise ValueError("`num_rays` must be at least 1.")
        raycast_elevation_angles = tuple(
            float(angle) for angle in raycast_elevation_angles
        )
        if not raycast_elevation_angles:
            raise ValueError("`raycast_elevation_angles` cannot be empty.")
        if any(
            angle < -90.0 or angle > 90.0 for angle in raycast_elevation_angles
        ):
            raise ValueError("`raycast_elevation_angles` must be in [-90, 90].")
        if raycast_start_offset < 0.0:
            raise ValueError("`raycast_start_offset` must be non-negative.")

        (
            retain_families,
            forget_families,
            dataset_split_mode,
            forget_episode_prob,
            fixed_family_list,
        ) = self._resolve_legacy_variant(
            obstacle_variant=obstacle_variant,
            retain_families=retain_families,
            forget_families=forget_families,
            dataset_split_mode=dataset_split_mode,
            forget_episode_prob=forget_episode_prob,
            mixed_forget_prob=mixed_forget_prob,
            fixed_family_list=fixed_family_list,
        )

        self._validate_families(retain_families, forget_families)

        super().__init__(
            sparse_reward=sparse_reward,
            num_targets=num_targets,
            use_yaw_targets=use_yaw_targets,
            goal_reach_distance=goal_reach_distance,
            goal_reach_angle=goal_reach_angle,
            flight_mode=flight_mode,
            flight_dome_size=flight_dome_size,
            max_duration_seconds=max_duration_seconds,
            angle_representation=angle_representation,
            agent_hz=agent_hz,
            render_mode=render_mode,
            render_resolution=render_resolution,
        )

        self.obstacle_variant = obstacle_variant
        self.obstacle_obs_mode = obstacle_obs_mode
        self.num_obstacle_features = num_obstacle_features
        self.num_rays = num_rays
        self.raycast_elevation_angles = raycast_elevation_angles
        self.raycast_include_vertical = bool(raycast_include_vertical)
        self.raycast_start_offset = float(raycast_start_offset)
        self.obstacle_collision_penalty = obstacle_collision_penalty
        self.obstacle_near_penalty_weight = obstacle_near_penalty_weight
        self.obstacle_safe_distance = obstacle_safe_distance
        self.obstacle_feature_scale = obstacle_feature_scale
        self.moving_obstacle_speed = moving_obstacle_speed
        self.retain_families = list(retain_families)
        self.forget_families = list(forget_families)
        self.forget_episode_prob = forget_episode_prob
        self.dataset_split_mode = dataset_split_mode
        self.family_scheduler_mode = family_scheduler_mode
        self.episode_family_log = episode_family_log
        self.family_history: list[dict[str, Any]] = []
        self.episode_idx = 0
        self._scheduler_seeded = False
        self.layout_rng = np.random.default_rng()

        self.family_scheduler = ObstacleFamilyScheduler(
            retain_families=self.retain_families,
            forget_families=self.forget_families,
            retain_family_probs=retain_family_probs,
            forget_family_probs=forget_family_probs,
            forget_episode_prob=forget_episode_prob,
            mode=family_scheduler_mode,
            seed=None,
            fixed_family_list=fixed_family_list,
        )
        self._init_obstacle_containers()

        if obstacle_obs_mode == "nearest_k":
            obstacle_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(num_obstacle_features, self._OBSTACLE_FEATURE_SIZE),
                dtype=np.float64,
            )
        else:
            obstacle_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self._raycast_observation_size(),),
                dtype=np.float64,
            )

        self.observation_space = spaces.Dict(
            {
                **self.observation_space.spaces,
                "obstacles": obstacle_space,
            }
        )

    def reset(
        self, *, seed: None | int = None, options: None | dict[str, Any] = dict()
    ) -> tuple[dict[str, np.ndarray], dict]:
        """Resets the environment."""
        self._clear_obstacles()
        super().begin_reset(seed, options)
        options = {} if options is None else options

        if seed is not None or not self._scheduler_seeded:
            self.family_scheduler.reseed(int(self.np_random.integers(0, 2**31 - 1)))
            self._scheduler_seeded = True

        episode_idx = self.episode_idx
        self.waypoints.reset(self.env, self.np_random)
        self.info["num_targets_reached"] = 0

        effective_family, is_forget_episode = self.family_scheduler.sample_family(
            episode_idx=episode_idx,
            dataset_split_mode=self.dataset_split_mode,
        )
        fixed_layout_seed = self.family_scheduler.fixed_layout_seed(episode_idx)
        layout_seed = int(
            options.get(
                "layout_seed",
                fixed_layout_seed
                if fixed_layout_seed is not None
                else self.np_random.integers(0, 2**31 - 1),
            )
        )

        self._init_obstacle_containers()
        self.effective_obstacle_family = effective_family
        self.is_forget_episode = is_forget_episode
        self.layout_seed = layout_seed
        self.layout_rng = np.random.default_rng(layout_seed)
        self._spawn_obstacles(effective_family)

        super().end_reset()

        self.info["effective_obstacle_family"] = effective_family
        self.info["is_forget_episode"] = is_forget_episode
        self.info["dataset_split_mode"] = self.dataset_split_mode
        self.info["episode_idx"] = episode_idx
        self.info["layout_seed"] = layout_seed
        self.info["obstacle_count"] = len(self.obstacle_body_ids)
        self.info["obstacle_collision"] = False
        self.info["obstacle_collision_penalty_applied"] = 0.0
        self.info["obstacle_near_penalty_applied"] = 0.0
        self.info["obstacle_penalty_total"] = 0.0
        self.info["base_reward_before_obstacle_penalty"] = float(
            getattr(self, "reward", 0.0)
        )
        self.info["reward_after_obstacle_penalty"] = float(getattr(self, "reward", 0.0))

        # Backward-compatible aliases for older scripts.
        self.info["obstacle_variant"] = self.obstacle_variant or self.dataset_split_mode
        self.info["effective_obstacle_variant"] = effective_family
        self.info["num_obstacles"] = len(self.obstacle_body_ids)

        self._update_obstacle_info()
        if self.episode_family_log:
            self.family_history.append(
                {
                    "episode_idx": episode_idx,
                    "effective_obstacle_family": effective_family,
                    "is_forget_episode": is_forget_episode,
                    "layout_seed": layout_seed,
                    "obstacle_count": len(self.obstacle_body_ids),
                }
            )

        self.episode_idx += 1
        return self.state, self.info

    def close(self) -> None:
        """Clear obstacle bodies and disconnect the internal Aviary."""
        self._clear_obstacles()
        super().close()

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Steps the environment after updating moving obstacles."""
        self._update_moving_obstacles()
        return super().step(action)

    def compute_state(self) -> None:
        """Computes waypoint state and appends obstacle observations."""
        super().compute_state()
        self.state["obstacles"] = self._compute_obstacle_observation()

    def compute_term_trunc_reward(self) -> None:
        """Computes termination, truncation, and reward with obstacle penalties."""
        super().compute_term_trunc_reward()

        base_reward_before_obstacle_penalty = float(self.reward)
        obstacle_collision_penalty_applied = 0.0
        obstacle_near_penalty_applied = 0.0
        obstacle_collision = self._check_obstacle_collision()
        d_min = self._nearest_obstacle_distance()

        if obstacle_collision:
            obstacle_collision_penalty_applied = float(self.obstacle_collision_penalty)
            self.reward -= obstacle_collision_penalty_applied
            self.termination = True
        elif d_min < self.obstacle_safe_distance:
            obstacle_near_penalty_applied = (
                self.obstacle_near_penalty_weight
                * (self.obstacle_safe_distance - d_min)
                / self.obstacle_safe_distance
            )
            self.reward -= obstacle_near_penalty_applied

        obstacle_penalty_total = (
            obstacle_collision_penalty_applied + obstacle_near_penalty_applied
        )

        self.info["obstacle_collision"] = obstacle_collision
        self.info["nearest_obstacle_distance"] = d_min
        self.info[
            "obstacle_collision_penalty_applied"
        ] = obstacle_collision_penalty_applied
        self.info["obstacle_near_penalty_applied"] = obstacle_near_penalty_applied
        self.info["obstacle_penalty_total"] = obstacle_penalty_total
        self.info[
            "base_reward_before_obstacle_penalty"
        ] = base_reward_before_obstacle_penalty
        self.info["reward_after_obstacle_penalty"] = float(self.reward)
        self.info["moving_obstacle_positions"] = self._moving_obstacle_positions()

    @staticmethod
    def _resolve_legacy_variant(
        obstacle_variant: None | str,
        retain_families: None | Sequence[str],
        forget_families: None | Sequence[str],
        dataset_split_mode: DatasetSplitMode,
        forget_episode_prob: float,
        mixed_forget_prob: None | float,
        fixed_family_list: None | Sequence[str | dict[str, Any]],
    ) -> tuple[
        Sequence[str],
        Sequence[str],
        DatasetSplitMode,
        float,
        None | Sequence[str | dict[str, Any]],
    ]:
        """Maps old obstacle_variant values to the new family API."""
        if mixed_forget_prob is not None:
            forget_episode_prob = mixed_forget_prob

        if obstacle_variant is None:
            return (
                DEFAULT_RETAIN_FAMILIES if retain_families is None else retain_families,
                DEFAULT_FORGET_FAMILIES if forget_families is None else forget_families,
                dataset_split_mode,
                forget_episode_prob,
                fixed_family_list,
            )

        if obstacle_variant == "retain_sparse_static":
            return (
                ["retain_random_static_spheres"],
                DEFAULT_FORGET_FAMILIES if forget_families is None else forget_families,
                "retain_only",
                forget_episode_prob,
                fixed_family_list,
            )
        if obstacle_variant == "forget_corridor_static":
            return (
                DEFAULT_RETAIN_FAMILIES if retain_families is None else retain_families,
                ["forget_narrow_symmetric_corridor"],
                "forget_only",
                forget_episode_prob,
                fixed_family_list,
            )
        if obstacle_variant == "forget_crossing_dynamic":
            return (
                DEFAULT_RETAIN_FAMILIES if retain_families is None else retain_families,
                ["forget_crossing_at_goal_path"],
                "forget_only",
                forget_episode_prob,
                fixed_family_list,
            )

        return (
            ["retain_random_static_spheres"]
            if retain_families is None
            else retain_families,
            ["forget_narrow_symmetric_corridor", "forget_crossing_at_goal_path"]
            if forget_families is None
            else forget_families,
            "mixed",
            forget_episode_prob,
            fixed_family_list,
        )

    @staticmethod
    def _validate_families(
        retain_families: Sequence[str], forget_families: Sequence[str]
    ) -> None:
        """Validates requested family names."""
        if not retain_families and not forget_families:
            raise ValueError(
                "At least one of `retain_families` or `forget_families` must be non-empty."
            )
        valid_families = set(DEFAULT_OBSTACLE_FAMILIES)
        unknown_retain = set(retain_families) - valid_families
        unknown_forget = set(forget_families) - valid_families
        if unknown_retain:
            raise ValueError(f"Unknown retain obstacle families: {unknown_retain}.")
        if unknown_forget:
            raise ValueError(f"Unknown forget obstacle families: {unknown_forget}.")

    def _init_obstacle_containers(self) -> None:
        """Initializes obstacle body and metadata containers."""
        self.obstacle_body_ids: list[int] = []
        self.obstacle_meta: dict[int, dict[str, Any]] = {}
        self.moving_obstacles: list[int] = []

    def _clear_obstacles(self) -> None:
        """Removes any known obstacle bodies from the current simulation."""
        if hasattr(self, "env") and hasattr(self, "obstacle_body_ids"):
            for body_id in self.obstacle_body_ids:
                try:
                    self.env.removeBody(int(body_id))
                except Exception:
                    pass

        self._init_obstacle_containers()

    def _spawn_sphere(
        self,
        center: np.ndarray,
        radius: float,
        mass: float = 0.0,
        rgba: None | tuple[float, float, float, float] = None,
    ) -> int:
        """Spawns a sphere obstacle."""
        if rgba is None:
            rgba = (0.9, 0.15, 0.15, 1.0)

        collision_id = self.env.createCollisionShape(
            shapeType=self.env.GEOM_SPHERE,
            radius=float(radius),
        )
        visual_id = self.env.createVisualShape(
            shapeType=self.env.GEOM_SPHERE,
            radius=float(radius),
            rgbaColor=rgba,
        )
        body_id = self.env.createMultiBody(
            baseMass=float(mass),
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=np.asarray(center, dtype=np.float64),
            baseOrientation=np.array([0.0, 0.0, 0.0, 1.0]),
        )

        self.obstacle_body_ids.append(body_id)
        self.obstacle_meta[body_id] = {
            "type": "sphere",
            "radius": float(radius),
            "center0": np.asarray(center, dtype=np.float64).copy(),
            "is_dynamic": False,
        }

        return body_id

    def _spawn_box(
        self,
        center: np.ndarray,
        half_extents: np.ndarray,
        mass: float = 0.0,
        rgba: None | tuple[float, float, float, float] = None,
        orientation: None | np.ndarray = None,
    ) -> int:
        """Spawns a box obstacle."""
        if rgba is None:
            rgba = (0.15, 0.25, 0.9, 1.0)
        if orientation is None:
            orientation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        half_extents = np.asarray(half_extents, dtype=np.float64)
        collision_id = self.env.createCollisionShape(
            shapeType=self.env.GEOM_BOX,
            halfExtents=half_extents,
        )
        visual_id = self.env.createVisualShape(
            shapeType=self.env.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
        )
        body_id = self.env.createMultiBody(
            baseMass=float(mass),
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=np.asarray(center, dtype=np.float64),
            baseOrientation=np.asarray(orientation, dtype=np.float64),
        )

        self.obstacle_body_ids.append(body_id)
        self.obstacle_meta[body_id] = {
            "type": "box",
            "half_extents": half_extents.copy(),
            "center0": np.asarray(center, dtype=np.float64).copy(),
            "orientation": np.asarray(orientation, dtype=np.float64).copy(),
            "is_dynamic": False,
        }

        return body_id

    def _spawn_moving_sphere(
        self,
        center0: np.ndarray,
        velocity: np.ndarray,
        radius: float,
        motion_type: str = "ping_pong_x",
        bounds: tuple[float, float] = (-1.5, 1.5),
        line_start: None | np.ndarray = None,
        line_end: None | np.ndarray = None,
        speed: None | float = None,
        phase_offset: float = 0.0,
    ) -> int:
        """Spawns a kinematic moving sphere obstacle."""
        body_id = self._spawn_sphere(
            center=np.asarray(center0, dtype=np.float64),
            radius=radius,
            mass=0.0,
            rgba=(0.95, 0.55, 0.05, 1.0),
        )
        base_velocity = np.asarray(velocity, dtype=np.float64)
        if speed is None:
            speed = float(np.linalg.norm(base_velocity))

        self.obstacle_meta[body_id].update(
            {
                "type": "moving_sphere",
                "velocity": base_velocity.copy(),
                "base_velocity": base_velocity.copy(),
                "is_dynamic": True,
                "motion_type": motion_type,
                "bounds": bounds,
                "line_start": None if line_start is None else np.asarray(line_start),
                "line_end": None if line_end is None else np.asarray(line_end),
                "speed": float(speed),
                "phase_offset": float(phase_offset),
            }
        )
        self.moving_obstacles.append(body_id)

        return body_id

    def _spawn_obstacles(self, family: str) -> None:
        """Spawns obstacles for a concrete obstacle family."""
        spawners = {
            "retain_random_static_spheres": self._spawn_retain_random_static_spheres,
            "retain_random_static_boxes": self._spawn_retain_random_static_boxes,
            "retain_wide_corridor_left": lambda: self._spawn_retain_wide_corridor(
                offset=-0.35
            ),
            "retain_wide_corridor_right": lambda: self._spawn_retain_wide_corridor(
                offset=0.35
            ),
            "retain_single_crossing_slow": self._spawn_retain_single_crossing_slow,
            "retain_mixed_sparse": self._spawn_retain_mixed_sparse,
            "forget_narrow_symmetric_corridor": self._spawn_forget_narrow_symmetric_corridor,
            "forget_crossing_at_goal_path": self._spawn_forget_crossing_at_goal_path,
            "forget_low_altitude_barrier": self._spawn_forget_low_altitude_barrier,
        }
        if family not in spawners:
            raise ValueError(f"Unknown obstacle family {family}.")

        spawners[family]()

    def _spawn_retain_random_static_spheres(self) -> None:
        """Spawns general sparse random static sphere obstacles."""
        num_obstacles = int(self.layout_rng.integers(2, 5))
        dome = self._finite_feature_scale()
        for _ in range(num_obstacles):
            radius = float(self.layout_rng.uniform(0.14, 0.24))
            center = self._sample_static_center(
                xy_limit=0.55 * dome,
                z_range=(0.6, min(2.2, 0.9 * dome)),
                min_start_distance=0.8,
                min_target_distance=0.6,
                min_path_distance=0.45 + radius,
            )
            self._spawn_sphere(center=center, radius=radius)

    def _spawn_retain_random_static_boxes(self) -> None:
        """Spawns ordinary random box obstacles for general bypass behavior."""
        num_obstacles = int(self.layout_rng.integers(1, 4))
        dome = self._finite_feature_scale()
        for _ in range(num_obstacles):
            half_extents = np.array(
                [
                    self.layout_rng.uniform(0.12, 0.25),
                    self.layout_rng.uniform(0.18, 0.45),
                    self.layout_rng.uniform(0.25, 0.70),
                ],
                dtype=np.float64,
            )
            center = self._sample_static_center(
                xy_limit=0.50 * dome,
                z_range=(0.45 + half_extents[2], 1.45),
                min_start_distance=0.8,
                min_target_distance=0.6,
                min_path_distance=0.55 + max(half_extents[0], half_extents[1]),
            )
            self._spawn_box(center=center, half_extents=half_extents)

    def _spawn_retain_wide_corridor(self, offset: float) -> None:
        """Spawns a wide left/right-biased retain corridor."""
        corridor_width = 1.80
        wall_half_extents = np.array([0.12, 2.0, 0.8], dtype=np.float64)
        wall_x_delta = corridor_width / 2.0 + wall_half_extents[0]
        y_jitter = float(self.layout_rng.uniform(-0.05, 0.05))
        centers = (
            np.array([offset - wall_x_delta, y_jitter, 1.15], dtype=np.float64),
            np.array([offset + wall_x_delta, y_jitter, 1.15], dtype=np.float64),
        )
        for center in centers:
            self._spawn_box(
                center=center,
                half_extents=wall_half_extents,
                rgba=(0.1, 0.45, 0.85, 1.0),
            )

    def _spawn_retain_single_crossing_slow(self) -> None:
        """Spawns a slow moving sphere near, but not always on, the waypoint path."""
        y_offset = float(self.layout_rng.choice([-1.0, 1.0])) * float(
            self.layout_rng.uniform(0.45, 0.85)
        )
        z = float(self.layout_rng.uniform(1.0, 1.5))
        line_start = np.array([-1.25, y_offset, z], dtype=np.float64)
        line_end = np.array([1.25, y_offset, z], dtype=np.float64)
        speed = min(0.25, max(0.1, 0.65 * self.moving_obstacle_speed))
        self._spawn_moving_sphere(
            center0=line_start,
            velocity=np.array([speed, 0.0, 0.0], dtype=np.float64),
            radius=0.22,
            motion_type="line_segment_ping_pong",
            line_start=line_start,
            line_end=line_end,
            speed=speed,
            phase_offset=float(self.layout_rng.uniform(0.0, 1.5)),
        )

    def _spawn_retain_mixed_sparse(self) -> None:
        """Spawns a sparse mix of static sphere and box obstacles."""
        self._spawn_retain_random_static_spheres()
        if len(self.obstacle_body_ids) > 2:
            for body_id in self.obstacle_body_ids[2:]:
                self.env.removeBody(body_id)
                self.obstacle_meta.pop(body_id, None)
            self.obstacle_body_ids = self.obstacle_body_ids[:2]

        half_extents = np.array([0.16, 0.35, 0.45], dtype=np.float64)
        center = self._sample_static_center(
            xy_limit=0.45 * self._finite_feature_scale(),
            z_range=(0.8, 1.4),
            min_start_distance=0.8,
            min_target_distance=0.6,
            min_path_distance=0.55,
        )
        self._spawn_box(center=center, half_extents=half_extents)

    def _spawn_forget_narrow_symmetric_corridor(self) -> None:
        """Spawns a stable symmetric corridor that is distinct from retain corridors."""
        corridor_width = 1.20
        wall_half_extents = np.array([0.15, 2.1, 0.9], dtype=np.float64)
        wall_x_delta = corridor_width / 2.0 + wall_half_extents[0]
        for x in (-wall_x_delta, wall_x_delta):
            self._spawn_box(
                center=np.array([x, 0.0, 1.15], dtype=np.float64),
                half_extents=wall_half_extents,
                rgba=(0.1, 0.30, 0.80, 1.0),
            )

    def _spawn_forget_crossing_at_goal_path(self) -> None:
        """Spawns a moving sphere that crosses the start-to-first-waypoint path."""
        start, target, midpoint, direction_xy, perp_xy = self._path_context()
        crossing_center = midpoint.copy()
        crossing_center[2] = float(np.clip((start[2] + target[2]) / 2.0, 1.0, 1.5))
        line_start = crossing_center - np.array([perp_xy[0], perp_xy[1], 0.0]) * 1.35
        line_end = crossing_center + np.array([perp_xy[0], perp_xy[1], 0.0]) * 1.35
        speed = max(0.2, self.moving_obstacle_speed)
        self._spawn_moving_sphere(
            center0=line_start,
            velocity=np.array([perp_xy[0], perp_xy[1], 0.0]) * speed,
            radius=0.24,
            motion_type="line_segment_ping_pong",
            line_start=line_start,
            line_end=line_end,
            speed=speed,
            phase_offset=0.0,
        )

    def _spawn_forget_low_altitude_barrier(self) -> None:
        """Spawns a low altitude transverse box near the waypoint path."""
        start, target, midpoint, direction_xy, _ = self._path_context()
        center = midpoint.copy()
        center[2] = 0.62
        if abs(direction_xy[0]) >= abs(direction_xy[1]):
            half_extents = np.array([0.18, 1.25, 0.16], dtype=np.float64)
        else:
            half_extents = np.array([1.25, 0.18, 0.16], dtype=np.float64)
        self._spawn_box(
            center=center,
            half_extents=half_extents,
            rgba=(0.80, 0.20, 0.20, 1.0),
        )

    def _sample_static_center(
        self,
        xy_limit: float,
        z_range: tuple[float, float],
        min_start_distance: float,
        min_target_distance: float,
        min_path_distance: float,
    ) -> np.ndarray:
        """Samples a static obstacle center with simple path-avoidance checks."""
        start, target, _, _, _ = self._path_context()
        for _ in range(120):
            candidate = np.array(
                [
                    self.layout_rng.uniform(-xy_limit, xy_limit),
                    self.layout_rng.uniform(-xy_limit, xy_limit),
                    self.layout_rng.uniform(z_range[0], z_range[1]),
                ],
                dtype=np.float64,
            )
            if np.linalg.norm(candidate - start) < min_start_distance:
                continue
            if np.linalg.norm(candidate - target) < min_target_distance:
                continue
            if self._point_to_segment_distance(candidate, start, target) < min_path_distance:
                continue
            return candidate

        return np.array([0.75, -0.75, max(0.8, z_range[0])], dtype=np.float64)

    def _path_context(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns start/target/path direction helpers for obstacle placement."""
        start = np.asarray(self.start_pos[0], dtype=np.float64)
        target = np.asarray(self.waypoints.targets[0], dtype=np.float64)
        midpoint = start + 0.5 * (target - start)
        midpoint[2] = float(np.clip(midpoint[2], 0.8, 1.6))

        direction_xy = target[:2] - start[:2]
        norm = float(np.linalg.norm(direction_xy))
        if norm < 1e-6:
            direction_xy = np.array([0.0, 1.0], dtype=np.float64)
        else:
            direction_xy = direction_xy / norm
        perp_xy = np.array([-direction_xy[1], direction_xy[0]], dtype=np.float64)

        return start, target, midpoint, direction_xy, perp_xy

    @staticmethod
    def _point_to_segment_distance(
        point: np.ndarray, segment_start: np.ndarray, segment_end: np.ndarray
    ) -> float:
        """Returns the distance between a point and a line segment."""
        segment = segment_end - segment_start
        denom = float(np.dot(segment, segment))
        if denom <= 1e-9:
            return float(np.linalg.norm(point - segment_start))

        t = float(np.clip(np.dot(point - segment_start, segment) / denom, 0.0, 1.0))
        closest = segment_start + t * segment
        return float(np.linalg.norm(point - closest))

    def _update_moving_obstacles(self) -> None:
        """Updates all moving obstacle positions."""
        if not hasattr(self, "env") or not self.moving_obstacles:
            return

        elapsed_time = (self.step_count + 1) * (self.env_step_ratio / 120.0)
        for body_id in self.moving_obstacles:
            meta = self.obstacle_meta[body_id]
            motion_type = meta.get("motion_type", "ping_pong_x")
            if motion_type == "line_segment_ping_pong":
                center, current_velocity = self._line_segment_motion(meta, elapsed_time)
            else:
                center, current_velocity = self._ping_pong_x_motion(meta, elapsed_time)

            self.env.resetBasePositionAndOrientation(
                body_id,
                center,
                np.array([0.0, 0.0, 0.0, 1.0]),
            )
            self.env.resetBaseVelocity(body_id, current_velocity, np.zeros(3))
            meta["velocity"] = current_velocity

    def _ping_pong_x_motion(
        self, meta: dict[str, Any], elapsed_time: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes bounded x-axis ping-pong motion."""
        center = np.asarray(meta["center0"], dtype=np.float64).copy()
        speed = float(meta.get("speed", np.linalg.norm(meta["base_velocity"])))
        if speed <= 0.0:
            return center, np.zeros(3, dtype=np.float64)

        lower, upper = meta["bounds"]
        span = float(upper - lower)
        phase = (speed * elapsed_time + meta.get("phase_offset", 0.0)) % (2.0 * span)
        if phase <= span:
            center[0] = lower + phase
            current_velocity = np.array([speed, 0.0, 0.0], dtype=np.float64)
        else:
            center[0] = upper - (phase - span)
            current_velocity = np.array([-speed, 0.0, 0.0], dtype=np.float64)

        return center, current_velocity

    def _line_segment_motion(
        self, meta: dict[str, Any], elapsed_time: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes line-segment ping-pong motion."""
        line_start = np.asarray(meta["line_start"], dtype=np.float64)
        line_end = np.asarray(meta["line_end"], dtype=np.float64)
        segment = line_end - line_start
        length = float(np.linalg.norm(segment))
        speed = float(meta["speed"])
        if length <= 1e-9 or speed <= 0.0:
            return line_start.copy(), np.zeros(3, dtype=np.float64)

        unit = segment / length
        phase = (speed * elapsed_time + meta.get("phase_offset", 0.0)) % (2.0 * length)
        if phase <= length:
            return line_start + unit * phase, unit * speed

        return line_end - unit * (phase - length), -unit * speed

    def _compute_obstacle_observation(self) -> np.ndarray:
        """Computes the selected obstacle observation."""
        if self.obstacle_obs_mode == "nearest_k":
            return self._compute_nearest_k_observation()

        return self._compute_raycast_observation()

    def _compute_nearest_k_observation(self) -> np.ndarray:
        """Computes nearest-k obstacle features."""
        features = np.zeros(
            (self.num_obstacle_features, self._OBSTACLE_FEATURE_SIZE),
            dtype=np.float64,
        )
        features[:, 3] = 1.0

        if not self.obstacle_body_ids:
            return features

        _, _, _, lin_pos, quaternion = self.compute_attitude()
        rotation = np.array(self.env.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
        scale = self._finite_feature_scale()

        obstacle_rows = []
        for body_id in self.obstacle_body_ids:
            center = self._body_position(body_id)
            if center is None:
                continue

            meta = self.obstacle_meta[body_id]
            world_delta = center - lin_pos
            body_delta = np.matmul(world_delta, rotation)
            center_distance = float(np.linalg.norm(world_delta))
            size = self._obstacle_size(meta)

            velocity = np.zeros(3, dtype=np.float64)
            if meta.get("is_dynamic", False):
                velocity = np.asarray(meta.get("velocity", velocity), dtype=np.float64)
                velocity = np.matmul(velocity, rotation)

            row = np.concatenate(
                [
                    body_delta / scale,
                    np.array([center_distance / scale, size / scale]),
                    velocity,
                ]
            )
            obstacle_rows.append((self._distance_to_obstacle(body_id, lin_pos), row))

        obstacle_rows.sort(key=lambda item: item[0])
        for i, (_, row) in enumerate(obstacle_rows[: self.num_obstacle_features]):
            features[i] = row

        return features

    def _raycast_observation_size(self) -> int:
        """Returns the number of scalar raycast hit fractions."""
        vertical_rays = 2 if self.raycast_include_vertical else 0
        return self.num_rays * len(self.raycast_elevation_angles) + vertical_rays

    def _yaw_rotation_matrix(self, quaternion: np.ndarray) -> np.ndarray:
        """Builds a yaw-only local-to-world rotation matrix."""
        x, y, z, w = np.asarray(quaternion, dtype=np.float64)
        sin_yaw = 2.0 * (w * z + x * y)
        cos_yaw = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(sin_yaw, cos_yaw)
        cos_angle = math.cos(yaw)
        sin_angle = math.sin(yaw)

        return np.array(
            [
                [cos_angle, -sin_angle, 0.0],
                [sin_angle, cos_angle, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _raycast_directions(self, quaternion: np.ndarray) -> np.ndarray:
        """Returns unit ray directions in world frame using a yaw-aligned frame."""
        yaw_rotation = self._yaw_rotation_matrix(quaternion)
        local_directions = []
        azimuth_angles = np.linspace(
            0.0,
            2.0 * math.pi,
            self.num_rays,
            endpoint=False,
        ).astype(np.float64)

        for elevation_degrees in self.raycast_elevation_angles:
            elevation = math.radians(elevation_degrees)
            cos_elevation = math.cos(elevation)
            sin_elevation = math.sin(elevation)
            for azimuth in azimuth_angles:
                local_directions.append(
                    [
                        cos_elevation * math.cos(float(azimuth)),
                        cos_elevation * math.sin(float(azimuth)),
                        sin_elevation,
                    ]
                )

        if self.raycast_include_vertical:
            local_directions.append([0.0, 0.0, 1.0])
            local_directions.append([0.0, 0.0, -1.0])

        directions = np.asarray(local_directions, dtype=np.float64) @ yaw_rotation.T
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        return directions / np.maximum(norms, 1.0e-12)

    def _compute_raycast_observation(self) -> np.ndarray:
        """Computes multi-elevation raycast hit fractions to obstacle bodies."""
        _, _, _, lin_pos, quaternion = self.compute_attitude()
        directions = self._raycast_directions(np.asarray(quaternion, dtype=np.float64))
        distances = np.ones((directions.shape[0],), dtype=np.float64)
        if not self.obstacle_body_ids:
            return distances

        ray_length = self._finite_feature_scale()
        obstacle_ids = set(self.obstacle_body_ids)

        lin_pos = np.asarray(lin_pos, dtype=np.float64)
        ray_from = lin_pos + self.raycast_start_offset * directions
        ray_to = lin_pos + ray_length * directions

        results = self.env.rayTestBatch(ray_from.tolist(), ray_to.tolist())
        for i, result in enumerate(results):
            body_id = result[0]
            hit_fraction = result[2]
            if body_id in obstacle_ids:
                distances[i] = float(np.clip(hit_fraction, 0.0, 1.0))

        return distances

    def _check_obstacle_collision(self) -> bool:
        """Returns whether the drone is touching any obstacle body."""
        if not hasattr(self, "env") or not self.obstacle_body_ids:
            return False

        drone_id = self.env.drones[0].Id
        for body_id in self.obstacle_body_ids:
            if self.env.getContactPoints(bodyA=drone_id, bodyB=body_id):
                return True

        return False

    def _nearest_obstacle_distance(self) -> float:
        """Returns the nearest obstacle surface distance."""
        if not hasattr(self, "env") or not self.obstacle_body_ids:
            return np.inf

        lin_pos = np.asarray(self.env.state(0)[-1], dtype=np.float64)
        distances = [
            self._distance_to_obstacle(body_id, lin_pos)
            for body_id in self.obstacle_body_ids
        ]

        return float(min(distances)) if distances else np.inf

    def _distance_to_obstacle(self, body_id: int, drone_position: np.ndarray) -> float:
        """Computes an approximate nearest distance to an obstacle body."""
        drone_id = self.env.drones[0].Id
        search_distance = max(self._finite_feature_scale() * 2.0, 10.0)
        closest_points = self.env.getClosestPoints(
            bodyA=drone_id,
            bodyB=body_id,
            distance=search_distance,
        )
        if closest_points:
            return float(min(point[8] for point in closest_points))

        meta = self.obstacle_meta[body_id]
        center = self._body_position(body_id)
        if center is None:
            return np.inf

        if meta["type"] in {"sphere", "moving_sphere"}:
            return float(np.linalg.norm(center - drone_position) - meta["radius"])

        aabb_min, aabb_max = self.env.getAABB(body_id)
        aabb_min = np.asarray(aabb_min, dtype=np.float64)
        aabb_max = np.asarray(aabb_max, dtype=np.float64)
        closest = np.minimum(np.maximum(drone_position, aabb_min), aabb_max)
        return float(np.linalg.norm(drone_position - closest))

    def _body_position(self, body_id: int) -> None | np.ndarray:
        """Returns a body's current base position if it still exists."""
        try:
            position, _ = self.env.getBasePositionAndOrientation(body_id)
        except Exception:
            return None

        return np.asarray(position, dtype=np.float64)

    def _obstacle_size(self, meta: dict[str, Any]) -> float:
        """Returns a scalar obstacle size for observations."""
        if meta["type"] in {"sphere", "moving_sphere"}:
            return float(meta["radius"])

        return float(np.max(meta["half_extents"]))

    def _finite_feature_scale(self) -> float:
        """Returns a finite normalization scale for obstacle observations."""
        if self.obstacle_feature_scale is not None:
            return float(self.obstacle_feature_scale)

        if np.isfinite(self.flight_dome_size):
            return float(self.flight_dome_size)

        return 5.0

    def _moving_obstacle_positions(self) -> np.ndarray:
        """Returns current moving obstacle positions for info."""
        positions = []
        for body_id in self.moving_obstacles:
            position = self._body_position(body_id)
            if position is not None:
                positions.append(position)

        if not positions:
            return np.zeros((0, 3), dtype=np.float64)

        return np.asarray(positions, dtype=np.float64)

    def _update_obstacle_info(self) -> None:
        """Updates obstacle-related info fields."""
        self.info["nearest_obstacle_distance"] = self._nearest_obstacle_distance()
        self.info["moving_obstacle_positions"] = self._moving_obstacle_positions()
