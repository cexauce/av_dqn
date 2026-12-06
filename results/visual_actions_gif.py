"""
Make a GIF illustrating visual actions: the focal window moves over the frame while the game plays.
Left: full game frame, outside of the focal window dimmed. Right: what the agent actually sees.
Run from the repository root: python results/visual_actions_gif.py
"""
import os
import sys
import random

import cv2
import numpy as np
import gymnasium as gym
import ale_py
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from dqn.wrappers import ActiveVision, MaxAndSkipEnv, WIDTH, HEIGHT

SCALE = 2          # upscale factor of the output panels
NUM_STEPS = 220    # agent steps (each step = 4 game frames)
HOLD = (3, 8)      # each visual action is held for a random number of steps in this range
ACTION_NAMES = {'L': 'LEFT', 'R': 'RIGHT', 'U': 'UP', 'D': 'DOWN', 'S': 'STAY'}


def render_panels(rgb, av, visual_action):
    h, w, _ = rgb.shape
    # focal window in 84x84 coordinates, mapped back to the original frame
    sx, sy = w / WIDTH, h / HEIGHT
    x0, x1 = round((av.fpx - av.a / 2) * sx), round((av.fpx + av.a / 2) * sx)
    y0, y1 = round((av.fpy - av.b / 2) * sy), round((av.fpy + av.b / 2) * sy)

    # left panel: dimmed frame with the focal window at full brightness
    full = (rgb * 0.3).astype(np.uint8)
    full[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
    full = cv2.resize(full, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(full, (x0 * SCALE, y0 * SCALE), (x1 * SCALE, y1 * SCALE), (255, 220, 0), 2)

    # right panel: the agent's masked 84x84 grayscale observation
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    seen = av.warp_frame(gray)[:, :, 0]
    seen = cv2.resize(seen, (h * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
    seen = cv2.cvtColor(seen, cv2.COLOR_GRAY2RGB)

    gap = np.full((h * SCALE, 8, 3), 255, dtype=np.uint8)
    canvas = np.concatenate([full, gap, seen], axis=1)

    # captions
    header = np.full((28, canvas.shape[1], 3), 255, dtype=np.uint8)
    img = Image.fromarray(np.concatenate([header, canvas], axis=0))
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), 'game frame + focal window', fill=(0, 0, 0))
    draw.text((w * SCALE + 16, 8), 'agent view (84x84)', fill=(0, 0, 0))
    draw.text((w * SCALE + 200, 8), f'visual action: {ACTION_NAMES[av.visual_actions[visual_action]]}',
              fill=(200, 0, 0))
    return img


def main(out_path='results/visual_actions.gif', seed=0):
    random.seed(seed)
    gym.register_envs(ale_py)
    env = MaxAndSkipEnv(gym.make('PongNoFrameskip-v4'), skip=4)
    rgb, _ = env.reset(seed=seed)
    av = ActiveVision()

    frames = []
    visual_action, hold = 4, 0
    for _ in range(NUM_STEPS):
        if hold == 0:
            visual_action = random.randrange(len(av.visual_actions))
            hold = random.randint(*HOLD)
        hold -= 1
        focal_point = (av.fpx, av.fpy)
        rgb, _, terminated, truncated, _ = av.step(env, env.action_space.sample(), visual_action)
        # blocked by a border: pick a new visual action on the next step
        if focal_point == (av.fpx, av.fpy):
            hold = 0
        frames.append(render_panels(rgb, av, visual_action))
        if terminated or truncated:
            rgb, _ = env.reset()

    frames = [f.quantize(colors=64) for f in frames]
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=60, loop=0, optimize=True)
    print(f'saved {out_path} ({len(frames)} frames, {os.path.getsize(out_path) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
