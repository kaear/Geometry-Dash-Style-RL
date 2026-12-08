"""Minimal Geometry Dash-style Gymnasium environment for CS 175.
Original starter scaffold; intentionally simplified and independent of browser clone.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

DISTANCE_MODES = ("normalized", "steps")


class GeometryDashEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, reward_mode="sparse", obstacles=None, max_steps=350,
                 progress_coef=0.01, reference_distance=None, distance_mode="normalized"):
        super().__init__()
        if reward_mode not in ("sparse", "shaped"):
            raise ValueError("reward_mode must be sparse or shaped")
        if distance_mode not in DISTANCE_MODES:
            raise ValueError(f"distance_mode must be one of {DISTANCE_MODES}")
        self.reward_mode = reward_mode
        self.distance_mode = distance_mode
        self.speed = 0.15
        self.distance_scale = self.speed if distance_mode == "steps" else 25.0
        self.gravity = 0.025
        self.jump_speed = 0.37
        self.level_end = 25.0
        self.max_steps = max_steps
        # Shaped reward = progress_coef * (distance advanced this step / reference_distance).
        # Default reference distance is the whole level, so total shaping over a level is
        # at most progress_coef (small vs. the +/-1 terminal reward).
        self.progress_coef = progress_coef
        self.reference_distance = reference_distance or self.level_end
        # (front position, obstacle width, obstacle height) in abstract units
        if obstacles is None:
            obstacles = [(6.0, 0.7, 0.6), (12.0, 0.7, 0.6), (18.0, 0.7, 0.6)]
        self.obstacles = tuple(sorted(obstacles))
        self.action_space = spaces.Discrete(2)  # 0=wait, 1=jump if grounded
        # [height, vertical velocity, grounded, dist1, height1, dist2, height2]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
        self.x = self.y = self.vy = 0.0
        self.steps = 0

    def _obs(self):
        upcoming = [(pos, width, height) for pos, width, height in self.obstacles
                    if pos + width >= self.x]
        features = []
        for pos, width, height in upcoming[:2]:
            features += [(pos - self.x) / self.distance_scale, height]
        while len(features) < 4:    # no obstacle left: far away, zero height
            features += [25.0 / self.distance_scale, 0.0]
        return np.asarray([self.y, self.vy, float(self.y <= 0.0)] + features,
                          dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = self.y = self.vy = 0.0
        self.steps = 0
        return self._obs(), {"progress": 0.0, "success": False}

    def advance(self, x, y, vy, action):
        """Compute one step of physics without changing the environment."""
        if action == 1 and y <= 0.0:
            vy = self.jump_speed
        vy -= self.gravity
        y = max(0.0, y + vy)
        if y == 0.0:
            vy = 0.0
        next_x = x + self.speed
        collided = any(next_x >= pos and x <= pos + width and y < height
                       for pos, width, height in self.obstacles)
        return next_x, y, vy, collided

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.x, self.y, self.vy, collided = self.advance(self.x, self.y, self.vy, int(action))
        self.steps += 1
        success = self.x >= self.level_end and not collided
        terminated = bool(collided or success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        reward = 1.0 if success else -1.0 if collided else 0.0
        if self.reward_mode == "shaped" and not terminated:
            reward += self.progress_coef * (self.speed / self.reference_distance)
        info = {"progress": min(self.x / self.level_end, 1.0),
                "success": success, "collision": collided, "steps": self.steps}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        return f"x={self.x:.2f} y={self.y:.2f} progress={100*self.x/self.level_end:.1f}%"
