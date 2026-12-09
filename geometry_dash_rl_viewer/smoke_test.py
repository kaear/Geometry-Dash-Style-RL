"""Verify Gymnasium API and run random + simple heuristic baselines."""
from geometry_env import GeometryDashEnv


def heuristic_action(observation):
    grounded = observation[2] > 0.5
    distance = observation[3] * 25.0
    return int(grounded and 1.5 < distance < 2.7)


def play(env, mode, episodes=20):
    successes, progresses = 0, []
    for ep in range(episodes):
        observation, _ = env.reset(seed=1000 + ep)
        done = False
        while not done:
            if mode == "random":
                action = env.action_space.sample()
            else:
                action = heuristic_action(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        successes += int(info["success"])
        progresses.append(info["progress"])
    print(f"{mode}: success={successes}/{episodes}; mean progress={sum(progresses)/episodes:.1%}")


def check_opening_jump_penalty():
    env = GeometryDashEnv(obstacles=[(4.4, 0.7, 0.6)], early_jump_penalty=0.05)
    env.reset()
    assert env.step(1)[1] == -0.05

    env.reset()
    for _ in range(8):
        env.step(0)
    # The jump clears by a rounding-sensitive margin on the last safe frame.
    assert env.step(1)[1] == 0.0
    while env.x <= 4.4 + 0.7:
        _, _, terminated, truncated, info = env.step(0)
        assert not terminated and not truncated
    assert info["spikes_cleared"] == 1


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = GeometryDashEnv()
    check_env(env, warn=True)
    check_opening_jump_penalty()
    play(env, "random")
    play(env, "heuristic")
