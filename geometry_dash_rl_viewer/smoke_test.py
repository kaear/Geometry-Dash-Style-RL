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


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = GeometryDashEnv()
    check_env(env, warn=True)
    play(env, "random")
    play(env, "heuristic")
