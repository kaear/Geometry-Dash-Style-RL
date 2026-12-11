"""Render a headless gameplay demo video (no screen recording needed).

Requires ffmpeg on PATH. Run from the repo root:
    python src/render_demo.py
Writes one clip per segment plus a combined video to demo/.
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "demo"
SEG_DIR = OUT / "demo-segments"
sys.path.insert(0, str(HERE))
os.chdir(REPO)

import pygame  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from geometry_env import VIEWPORT_SCALE as SCALE, VIEWPORT_WIDTH, GeometryDashEnv, camera_left  # noqa: E402
from hand_levels import HAND_LEVELS  # noqa: E402
from levels import generate_level  # noqa: E402

W, H, FPS = 1280, 720, 45  # one simulation step per frame = the viewer's default speed
GW, GH, GROUND_Y, PLAYER = VIEWPORT_WIDTH, 410, 310, 19
BG, PANEL, HUD = (13, 20, 32), (17, 25, 39), (27, 40, 56)
GROUND, EDGE, CYAN, SPIKE = (38, 60, 82), (85, 127, 158), (72, 206, 232), (255, 149, 101)
WHITE, MUTED, GREEN, TEAL, RED = (230, 238, 247), (151, 167, 185), (133, 233, 151), (94, 234, 212), (255, 99, 99)

DIRECT = ("models/final-study/direct-shaped-44.zip", "Direct training + progress shaping · seed 44")
CURRIC = ("models/final-study/curriculum-sparse-45.zip", "Curriculum + sparse reward · seed 45")
HAND = {lv.name: lv for lv in HAND_LEVELS}

# (title, tag, policy, obstacles, note)
SEGMENTS = [
    ("Easy level", "AUTO-GENERATED · EASY · UNSEEN TEST LEVEL", DIRECT,
     generate_level("easy", 3000).obstacles, "Clears 32/32 easy test levels"),
    ("Medium level", "AUTO-GENERATED · MEDIUM · UNSEEN TEST LEVEL", DIRECT,
     generate_level("medium", 3000).obstacles, "Clears 32/32 medium test levels"),
    ("Hard level: a rare clear", "AUTO-GENERATED · HARD · UNSEEN TEST LEVEL", DIRECT,
     generate_level("hard", 3006).obstacles, "One of only 2/32 hard test levels it finishes"),
    ("Hard level: the typical outcome", "AUTO-GENERATED · HARD · UNSEEN TEST LEVEL", DIRECT,
     generate_level("hard", 3000).obstacles, "Most hard runs end around 40–45% of the way"),
    ("Hand-made: double spike pairs", "HAND-DESIGNED PROBE LEVEL", DIRECT,
     HAND["double-pair"].obstacles, "Clears both pairs (the jump heuristic can't)"),
    ("Hand-made: dense spike run", "HAND-DESIGNED PROBE LEVEL", DIRECT,
     HAND["dense-2.4-long"].obstacles, "No agent clears 8 spikes at the tightest spacing"),
    ("Curriculum agent on an easy level", "AUTO-GENERATED · EASY · UNSEEN TEST LEVEL", CURRIC,
     generate_level("easy", 3000).obstacles, "After moving on to hard levels, it clears 0/32 easy test levels"),
]

pygame.init()
font = lambda size, bold=False: pygame.font.SysFont("arial", size, bold=bold)  # noqa: E731
F_KICK, F_TITLE, F_SUB = font(15, True), font(34, True), font(18)
F_HUD, F_BANNER, F_NOTE = font(20), font(40, True), font(19, True)
models = {}


def draw_game(env, info, action, crashed, done):
    surf = pygame.Surface((GW, GH))
    surf.fill(PANEL)
    cam = camera_left(env.x) * SCALE
    pygame.draw.rect(surf, GROUND, (0, GROUND_Y, GW, GH - GROUND_Y))
    pygame.draw.line(surf, EDGE, (0, GROUND_Y), (GW, GROUND_Y), 2)
    for t in range(32):
        px = int(t * SCALE - cam)
        if -20 <= px <= GW:
            pygame.draw.line(surf, (53, 83, 109), (px, GROUND_Y + 8), (px, GH), 1)
    for pos, width, height in env.obstacles:
        px, w, h = int(pos * SCALE - cam), max(8, int(width * SCALE)), max(9, int(height * SCALE))
        pygame.draw.polygon(surf, SPIKE, [(px, GROUND_Y), (px + w // 2, GROUND_Y - h), (px + w, GROUND_Y)])
    fx = int(env.level_end * SCALE - cam)
    pygame.draw.line(surf, GREEN, (fx, 100), (fx, GROUND_Y), 3)
    surf.blit(font(15).render("FINISH", True, GREEN), (fx - 20, 80))
    x, y = int(env.x * SCALE - cam), int(GROUND_Y - env.y * SCALE - PLAYER)
    pygame.draw.rect(surf, RED if crashed else CYAN, (x, y, PLAYER, PLAYER), border_radius=3)
    pygame.draw.rect(surf, WHITE, (x + 4, y + 4, 4, 4), border_radius=1)
    pygame.draw.rect(surf, WHITE, (x + 11, y + 4, 4, 4), border_radius=1)
    pygame.draw.rect(surf, HUD, (0, 0, GW, 56))
    total = len(env.obstacles)
    hud = (f"Progress: {info.get('progress', 0):.0%}     Spikes cleared: {info.get('spikes_cleared', 0)} / {total}"
           f"     Action: {'JUMP' if action else 'WAIT'}")
    surf.blit(F_HUD.render(hud, True, WHITE), (18, 17))
    return surf


def frame(screen, seg, idx, game, banner=None):
    title, tag, (_, policy_label), _, note = seg
    screen.fill(BG)
    screen.blit(F_KICK.render("CS 175  /  GAMEPLAY DEMONSTRATION", True, TEAL), (50, 22))
    step = F_KICK.render(f"{idx + 1} / {len(SEGMENTS)}", True, MUTED)
    screen.blit(step, (W - 50 - step.get_width(), 22))
    screen.blit(F_TITLE.render(title, True, WHITE), (50, 44))
    screen.blit(F_SUB.render(f"PPO agent  ·  {policy_label}", True, MUTED), (50, 88))
    chip = F_KICK.render(tag, True, BG)
    pygame.draw.rect(screen, TEAL, (W - 66 - chip.get_width(), 86, chip.get_width() + 16, 26), border_radius=6)
    screen.blit(chip, (W - 58 - chip.get_width(), 91))
    gw = W - 100
    scaled = pygame.transform.smoothscale(game, (gw, int(GH * gw / GW)))
    screen.blit(scaled, (50, 128))
    pygame.draw.rect(screen, (40, 56, 76), (50, 128, gw, scaled.get_height()), 1, border_radius=4)
    if banner:
        text, color = banner
        img = F_BANNER.render(text, True, color)
        bx, by = (W - img.get_width()) // 2, 128 + 130
        pad = pygame.Surface((img.get_width() + 48, img.get_height() + 24), pygame.SRCALPHA)
        pad.fill((10, 15, 25, 220))
        screen.blit(pad, (bx - 24, by - 12))
        screen.blit(img, (bx, by))
    screen.blit(F_NOTE.render(note, True, WHITE), (50, 128 + scaled.get_height() + 18))
    screen.blit(F_KICK.render("DETERMINISTIC PLAYBACK  ·  REAL-TIME SPEED  ·  NOT TRAINED ON THIS LEVEL",
                              True, MUTED), (50, H - 34))
    return pygame.image.tostring(screen, "RGB")


def render_segment(idx, seg, path):
    model_path = seg[2][0]
    model = models.setdefault(model_path, PPO.load(model_path, device="cpu"))
    env = GeometryDashEnv(obstacles=seg[3], distance_mode=getattr(model, "distance_mode", "normalized"),
                          observation_mode=getattr(model, "observation_mode", "local"))
    obs, info = env.reset(seed=0)
    screen = pygame.Surface((W, H))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                           "-r", "30", str(path)], stdin=subprocess.PIPE)
    write = ff.stdin.write
    game = draw_game(env, info, 0, False, False)
    for _ in range(int(FPS * 0.7)):  # brief look at the level before it starts
        write(frame(screen, seg, idx, game))
    done, action = False, 0
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        action = int(a)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        game = draw_game(env, info, action, bool(info.get("collision")), done)
        write(frame(screen, seg, idx, game))
    if info.get("success"):
        banner = ("LEVEL COMPLETE", GREEN)
    elif info.get("collision"):
        banner = (f"CRASHED  ·  {info.get('progress', 0):.0%} of the way", SPIKE)
    else:
        banner = ("TIME LIMIT", SPIKE)
    for _ in range(int(FPS * 1.4)):
        write(frame(screen, seg, idx, game, banner))
    ff.stdin.close()
    ff.wait()
    return bool(info.get("success")), info.get("progress", 0)


if __name__ == "__main__":
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, seg in enumerate(SEGMENTS):
        path = SEG_DIR / f"{i + 1:02d} {seg[0].replace(':', ' -')}.mp4"
        ok, prog = render_segment(i, seg, path)
        print(f"{path.name}: {'success' if ok else 'fail'} at {prog:.0%}")
        paths.append(path)
    listing = SEG_DIR / "concat.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in paths))
    full = OUT / "Gameplay Demo - Full.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(full)], check=True)
    listing.unlink()
    print("wrote", full)
