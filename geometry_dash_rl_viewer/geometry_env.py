"""Minimal Geometry Dash-style Gymnasium environment for CS 175.
Original starter scaffold; intentionally simplified and independent of browser clone.
"""
from math import floor, isfinite, sqrt

import numpy as np
import gymnasium as gym
from gymnasium import spaces

DISTANCE_MODES = ("normalized", "steps")
REWARD_MODES = ("sparse", "shaped", "clearance")
DEFAULT_SHAPING_COEF = 0.01
SPIKE_WIDTH = 0.7
LOOKAHEAD_SPIKES = {"local": 2, "four-spikes": 4}
OBSERVATION_MODES = (*LOOKAHEAD_SPIKES, "screen")
VIEWPORT_WIDTH = 1000
VIEWPORT_SCALE = 35.0  # pixels per world unit
SCREEN_SPIKE_SLOTS = 16  # At most eight double-spike groups on a generated level.


def camera_left(player_x):
    """Left edge of the viewer in world coordinates."""
    return max(0.0, player_x - VIEWPORT_WIDTH * 0.25 / VIEWPORT_SCALE)


class GeometryDashEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, reward_mode="sparse", obstacles=None, max_steps=350,
                 progress_coef=DEFAULT_SHAPING_COEF, reference_distance=None, distance_mode="normalized",
                 observation_mode="local", early_jump_penalty=0.0):
        super().__init__()
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if distance_mode not in DISTANCE_MODES:
            raise ValueError(f"distance_mode must be one of {DISTANCE_MODES}")
        if observation_mode not in OBSERVATION_MODES:
            raise ValueError(f"observation_mode must be one of {OBSERVATION_MODES}")
        if not isfinite(early_jump_penalty) or early_jump_penalty < 0:
            raise ValueError("early_jump_penalty must be finite and nonnegative")
        self.reward_mode = reward_mode
        self.distance_mode = distance_mode
        self.observation_mode = observation_mode
        self.early_jump_penalty = early_jump_penalty
        self.speed = 0.15
        self.distance_scale = self.speed if distance_mode == "steps" else 25.0
        self.gravity = 0.025
        self.jump_speed = 0.37
        self.level_end = 25.0
        self.max_steps = max_steps
        # The coefficient caps the total clearance bonus and, with the default
        # reference distance of one level, the total forward-progress bonus.
        self.progress_coef = progress_coef
        self.reference_distance = reference_distance or self.level_end
        # (front position, obstacle width, obstacle height) in abstract units
        if obstacles is None:
            obstacles = [(x, SPIKE_WIDTH, 0.6) for x in (6.0, 12.0, 18.0)]
        self.obstacles = tuple(sorted(obstacles))
        self.action_space = spaces.Discrete(2)  # 0=wait, 1=jump if grounded
        # Both formats start with height, vertical velocity, and grounded state.
        # Lookahead adds distance/height pairs. Screen adds the finish and spike geometry.
        if observation_mode == "screen":
            size = 4 + 3 * SCREEN_SPIKE_SLOTS
        else:
            size = 3 + 2 * LOOKAHEAD_SPIKES[observation_mode]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.x = self.y = self.vy = 0.0
        self.steps = self.spikes_cleared = 0

    def _obs(self):
        player = [self.y, self.vy, float(self.y <= 0.0)]
        if self.observation_mode == "screen":
            return np.asarray(player + self._screen_features(), dtype=np.float32)
        slots = LOOKAHEAD_SPIKES[self.observation_mode]
        upcoming = [(pos, height) for pos, width, height in self.obstacles
                    if pos + width >= self.x][:slots]
        features = []
        for pos, height in upcoming:
            features.extend(((pos - self.x) / self.distance_scale, height))
        features.extend([25.0 / self.distance_scale, 0.0] * (slots - len(upcoming)))
        return np.asarray(player + features, dtype=np.float32)

    def _screen_features(self):
        left = camera_left(self.x)
        right = left + VIEWPORT_WIDTH / VIEWPORT_SCALE
        far = 25.0 / self.distance_scale
        finish = (self.level_end - self.x) / self.distance_scale if left <= self.level_end < right else far
        features = [finish]
        for pos, width, height in self.obstacles:
            if pos < right and pos + width >= left:
                features.extend(((pos - self.x) / self.distance_scale, width, height))
        visible_count = (len(features) - 1) // 3
        if visible_count > SCREEN_SPIKE_SLOTS:
            raise ValueError(f"Screen observation supports up to {SCREEN_SPIKE_SLOTS} visible spikes")
        features.extend([far, 0.0, 0.0] * (SCREEN_SPIKE_SLOTS - visible_count))
        return features

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = self.y = self.vy = 0.0
        self.steps = self.spikes_cleared = 0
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

    def opening_jump_too_early(self):
        """Check whether a jump now would descend too soon to clear the first spike."""
        if self.y > 0.0 or not self.obstacles:
            return False
        pos, width, height = self.obstacles[0]
        if self.x >= pos or height <= 0.0:
            return False
        # Discrete jump height after n frames is n*(jump_speed - gravity/2) - gravity*n²/2.
        linear = self.jump_speed - self.gravity / 2
        discriminant = linear ** 2 - 2 * self.gravity * height
        if discriminant < 0:
            return False
        last_clear_frame = floor((linear + sqrt(discriminant)) / self.gravity)
        # Match the simulator's repeated additions and strict trailing-edge check.
        safe_x = self.x
        for _ in range(last_clear_frame):
            safe_x += self.speed
        return safe_x <= pos + width

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        previous_x = self.x
        early_jump = self.early_jump_penalty and action == 1 and self.opening_jump_too_early()
        self.x, self.y, self.vy, collided = self.advance(self.x, self.y, self.vy, int(action))
        self.steps += 1
        success = self.x >= self.level_end and not collided
        terminated = bool(collided or success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        reward = 1.0 if success else -1.0 if collided else 0.0
        cleared = 0
        if not collided:
            cleared = sum(previous_x <= pos + width < self.x for pos, width, _ in self.obstacles)
            self.spikes_cleared += cleared
        if not terminated:
            if self.reward_mode == "shaped":
                reward += self.progress_coef * (self.speed / self.reference_distance)
            elif self.reward_mode == "clearance" and cleared:
                reward += self.progress_coef * cleared / len(self.obstacles)
            if early_jump:
                reward -= self.early_jump_penalty
        info = {"progress": min(self.x / self.level_end, 1.0),
                "success": success, "collision": collided, "steps": self.steps,
                "spikes_cleared": self.spikes_cleared}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        return f"x={self.x:.2f} y={self.y:.2f} progress={100*self.x/self.level_end:.1f}%"
