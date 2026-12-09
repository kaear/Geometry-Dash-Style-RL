"""Choose jumps by simulating the next two observed spikes."""
from geometry_env import SPIKE_WIDTH, GeometryDashEnv
from levels import find_solution

# Distances are reported in float32. Give reconstructed spike edges enough
# margin to avoid choosing a trajectory that only clears due to rounding.
EDGE_MARGIN = 1e-5


class TimingController:
    """Use the seven-feature, normalized observation as the only level input."""

    def __init__(self, wait_frames=1):
        self.wait_frames = wait_frames
        self.simulation = GeometryDashEnv(obstacles=[])

    def __call__(self, observation):
        if observation[2] <= 0.5:
            return 0
        spikes = []
        for distance, height in zip(observation[3:7:2], observation[4:7:2]):
            if height > 0:
                front = float(distance) * self.simulation.distance_scale
                spikes.append((front - EDGE_MARGIN, SPIKE_WIDTH + 2 * EDGE_MARGIN, float(height)))
        if not spikes:
            return 0

        self.simulation.obstacles = tuple(spikes)
        front, width, _ = spikes[-1]
        self.simulation.level_end = front + width + self.simulation.speed
        if self._can_clear_after((0,) * self.wait_frames):
            return 0
        return int(self._can_clear_after((1,)))

    def _can_clear_after(self, prefix):
        env = self.simulation
        env.reset()
        for action in prefix:
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return info["success"]
        return find_solution(env, from_current=True) is not None
