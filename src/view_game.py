"""Play or watch the exact starter GeometryDashEnv with a Pygame window.

Run from this directory:
    python view_game.py --mode manual
    python view_game.py --mode heuristic
    python view_game.py --mode ppo
"""
import argparse
from pathlib import Path

import pygame
from geometry_env import (
    DEFAULT_SHAPING_COEF, REWARD_MODES, VIEWPORT_SCALE, VIEWPORT_WIDTH, GeometryDashEnv, camera_left,
)

from hand_levels import HAND_LEVELS
from levels import DIFFICULTIES, generate_level
from smoke_test import heuristic_action
from timing_agent import TimingController

WIDTH, HEIGHT = VIEWPORT_WIDTH, 410
GROUND_Y = 310
SCALE = VIEWPORT_SCALE
PLAYER_SIZE = 19
BG = (17, 25, 39)
GROUND = (38, 60, 82)
EDGE = (85, 127, 158)
CYAN = (72, 206, 232)
SPIKE = (255, 149, 101)
WHITE = (230, 238, 247)
MUTED = (151, 167, 185)


def choose_action(mode, env, observation, model, keys, *, deterministic=True):
    if mode == 'manual':
        return 1 if keys[pygame.K_SPACE] or keys[pygame.K_UP] else 0
    if mode == 'random':
        return int(env.action_space.sample())
    if mode == 'heuristic':
        return heuristic_action(observation)
    action, _ = model.predict(observation, deterministic=deterministic)
    return int(action)


def main():
    parser = argparse.ArgumentParser(description='Geometry Dash RL live viewer')
    parser.add_argument('--mode', choices=['manual', 'random', 'heuristic', 'timing', 'ppo', 'dqn'],
                        default='manual')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--fps', type=int, default=45, help='Simulation steps per second, 1-240')
    parser.add_argument('--reward-mode', choices=REWARD_MODES, default='sparse')
    parser.add_argument('--difficulty', choices=DIFFICULTIES)
    parser.add_argument('--level-seed', type=int)
    parser.add_argument('--hand-level', choices=[level.name for level in HAND_LEVELS],
                        help='a hand-designed layout from hand_levels.py')
    parser.add_argument('--sample-actions', action='store_true',
                        help="use a trained agent's exploration policy")
    args = parser.parse_args()
    if not (1 <= args.fps <= 240):
        parser.error('--fps must be between 1 and 240')
    if args.sample_actions and args.mode not in ('ppo', 'dqn'):
        parser.error('--sample-actions requires --mode ppo or dqn')

    if args.hand_level and (args.difficulty or args.level_seed is not None):
        parser.error('--hand-level cannot be combined with --difficulty or --level-seed')
    if bool(args.difficulty) != (args.level_seed is not None):
        parser.error('--difficulty and --level-seed must be supplied together')
    layout = generate_level(args.difficulty, args.level_seed) if args.difficulty else None
    hand = next((level for level in HAND_LEVELS if level.name == args.hand_level), None)
    model = None
    if args.mode in ('ppo', 'dqn'):
        from evaluate_policy import MODEL_TYPES

        if args.mode == 'dqn' and args.model is None:
            parser.error('--mode dqn requires --model')
        model_path = args.model or Path('models/ppo_fixed_level_v2.zip')
        if not model_path.is_file():
            parser.error(f'checkpoint not found: {model_path}')
        model = MODEL_TYPES[args.mode].load(model_path, device='cpu')
    env = GeometryDashEnv(
        reward_mode=args.reward_mode, obstacles=hand.obstacles if hand else (layout.obstacles if layout else None),
        distance_mode=getattr(model, "distance_mode", "normalized"),
        observation_mode=getattr(model, "observation_mode", "local"),
        progress_coef=getattr(model, "shaping_coef", DEFAULT_SHAPING_COEF),
    )
    if model is not None and model.observation_space != env.observation_space:
        parser.error(
            f'checkpoint expects observations with shape {model.observation_space.shape}; '
            f'environment provides {env.observation_space.shape}'
        )

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    caption = f"CS 175 Geometry Dash — {args.mode.upper()}"
    if args.sample_actions:
        caption += " (sampled)"
    if layout:
        pygame.display.set_caption(f"{caption} — {layout.id}")
    elif hand:
        pygame.display.set_caption(f"{caption} — hand: {hand.name}")
    else:
        pygame.display.set_caption(caption)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('arial', 20)
    small = pygame.font.SysFont('arial', 15)
    obs, info = env.reset(seed=0)
    timing_controller = TimingController() if args.mode == 'timing' else None
    wins, attempts, steps = 0, 1, 0
    paused, finished = False, False
    last_action = 0
    outcome = ''

    def restart():
        nonlocal obs, info, attempts, steps, finished, outcome, paused
        obs, info = env.reset(seed=attempts)
        attempts += 1
        steps = 0
        finished = False
        outcome = ''
        paused = False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    restart()
                elif event.key == pygame.K_n and layout:
                    layout = generate_level(layout.difficulty, layout.seed + 1)
                    env.obstacles = layout.obstacles
                    pygame.display.set_caption(f"{caption} — {layout.id}")
                    restart()
                elif event.key == pygame.K_p:
                    paused = not paused

        if not paused and not finished:
            if timing_controller is not None:
                last_action = timing_controller(obs)
            else:
                last_action = choose_action(
                    args.mode, env, obs, model, pygame.key.get_pressed(),
                    deterministic=not args.sample_actions,
                )
            obs, reward, terminated, truncated, info = env.step(last_action)
            steps += 1
            if terminated or truncated:
                finished = True
                if info.get('success'):
                    wins += 1
                    outcome = 'LEVEL COMPLETE!'
                elif info.get('collision'):
                    outcome = 'COLLISION — press R to try again'
                else:
                    outcome = 'TIME LIMIT — press R to try again'

        screen.fill(BG)
        # Camera follows player, beginning after the first few world units.
        cam_x = camera_left(env.x) * SCALE
        pygame.draw.rect(screen, GROUND, (0, GROUND_Y, WIDTH, HEIGHT-GROUND_Y))
        pygame.draw.line(screen, EDGE, (0, GROUND_Y), (WIDTH, GROUND_Y), 2)
        # Ground markers convey horizontal movement visually.
        for t in range(0, 32):
            px = int(t * SCALE - cam_x)
            if -20 <= px <= WIDTH:
                pygame.draw.line(screen, (53, 83, 109), (px, GROUND_Y+8), (px, HEIGHT), 1)

        for pos, width, height in env.obstacles:
            px = int(pos * SCALE - cam_x)
            obstacle_w = max(8, int(width * SCALE))
            obstacle_h = max(9, int(height * SCALE))
            pygame.draw.polygon(screen, SPIKE,
                                [(px, GROUND_Y), (px+obstacle_w//2, GROUND_Y-obstacle_h),
                                 (px+obstacle_w, GROUND_Y)])
        finish_x = int(env.level_end * SCALE - cam_x)
        pygame.draw.line(screen, (133, 233, 151), (finish_x, 55), (finish_x, GROUND_Y), 3)
        end_text = small.render('FINISH', True, (133, 233, 151))
        screen.blit(end_text, (finish_x-20, 40))

        player_x = int(env.x*SCALE-cam_x)
        player_y = int(GROUND_Y-env.y*SCALE-PLAYER_SIZE)
        pygame.draw.rect(screen, CYAN, (player_x, player_y, PLAYER_SIZE, PLAYER_SIZE), border_radius=3)
        pygame.draw.rect(screen, WHITE, (player_x+4, player_y+4, 4, 4), border_radius=1)
        pygame.draw.rect(screen, WHITE, (player_x+11, player_y+4, 4, 4), border_radius=1)

        pygame.draw.rect(screen, (27, 40, 56), (0, 0, WIDTH, 92))
        ui = (
            f'Mode: {args.mode.upper()}    Progress: {info.get("progress", 0):.1%}    '
            f'Spikes cleared: {info.get("spikes_cleared", 0)}    Attempt: {attempts}    '
            f'Wins: {wins}    Action: {"JUMP" if last_action else "WAIT"}'
        )
        screen.blit(font.render(ui, True, WHITE), (18, 15))
        tip = 'SPACE/UP jump (manual)  |  P pause  |  R restart  |  ESC exit'
        if layout:
            tip += '  |  N next layout'
        screen.blit(small.render(tip, True, MUTED), (18, 49))
        if finished:
            text = font.render(outcome, True, (133, 233, 151) if info.get('success') else SPIKE)
            screen.blit(text, (18, 70))
        elif paused:
            screen.blit(font.render('PAUSED', True, SPIKE), (18, 70))
        pygame.display.flip()
        clock.tick(args.fps)

    env.close()
    pygame.quit()


if __name__ == '__main__':
    main()
