"""
Make a GIF illustrating visual actions: the focal window moves over the frame while the game plays.
Left: full game frame, outside of the focal window dimmed. Right: what the agent actually sees.
With --vision logpolar, a middle panel shows what the log-polar sensor perceives mapped back on the screen.
Run from the repository root: python results/visual_actions_gif.py [--vision logpolar]
"""
import argparse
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


def upscale(img, size):
    img = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img


def render_panels(rgb, av, visual_action):
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # left panel: dimmed frame with the focal window (or log-polar disk) at full brightness
    full = (rgb * 0.3).astype(np.uint8)
    if av.vision == "logpolar":
        (cx, cy), radius = av.focal_point_in(rgb)
        window = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(window, (round(cx), round(cy)), round(radius), 255, -1)
        full[window > 0] = rgb[window > 0]
        full = upscale(full, (w * SCALE, h * SCALE))
        cv2.circle(full, (round(cx * SCALE), round(cy * SCALE)), round(radius * SCALE), (255, 220, 0), 2)
    else:
        # focal window in 84x84 coordinates, mapped back to the original frame
        sx, sy = w / WIDTH, h / HEIGHT
        x0, x1 = round((av.fpx - av.a / 2) * sx), round((av.fpx + av.a / 2) * sx)
        y0, y1 = round((av.fpy - av.b / 2) * sy), round((av.fpy + av.b / 2) * sy)
        full[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
        full = upscale(full, (w * SCALE, h * SCALE))
        cv2.rectangle(full, (x0 * SCALE, y0 * SCALE), (x1 * SCALE, y1 * SCALE), (255, 220, 0), 2)
    panels = [(full, 'game frame + focal window' if av.vision == "mask" else 'game frame + log-polar sensor')]

    # middle panel (log-polar): what the sensor perceives, mapped back on the screen
    if av.vision == "logpolar":
        panels.append((upscale(av.retina(gray), (w * SCALE, h * SCALE)), 'perceived (retina)'))

    # right panel: the agent's observation
    seen = av.warp_frame(gray)[:, :, 0]
    caption = f'agent view ({seen.shape[1]}x{seen.shape[0]})' if av.vision == "mask" else 'agent view (angle x log r)'
    panels.append((upscale(seen, (h * SCALE, h * SCALE)), caption))

    gap = np.full((h * SCALE, 8, 3), 255, dtype=np.uint8)
    canvas = np.concatenate(sum([[p, gap] for p, _ in panels], [])[:-1], axis=1)

    # captions
    header = np.full((44, canvas.shape[1], 3), 255, dtype=np.uint8)
    img = Image.fromarray(np.concatenate([header, canvas], axis=0))
    draw = ImageDraw.Draw(img)
    x = 0
    for panel, caption in panels:
        draw.text((x + 8, 6), caption, fill=(0, 0, 0))
        x += panel.shape[1] + gap.shape[1]
    draw.text((8, 24), f'visual action: {ACTION_NAMES[av.visual_actions[visual_action]]}', fill=(200, 0, 0))
    return img


def main(out_path, vision, seed=0):
    random.seed(seed)
    gym.register_envs(ale_py)
    env = MaxAndSkipEnv(gym.make('PongNoFrameskip-v4'), skip=4)
    rgb, _ = env.reset(seed=seed)
    av = ActiveVision(vision)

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
    parser = argparse.ArgumentParser(description='Visual actions GIF')
    parser.add_argument('--vision', type=str, default="mask", choices=["mask", "logpolar"])
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()
    default_out = 'results/visual_actions.gif' if args.vision == "mask" else 'results/logpolar_vision.gif'
    main(args.out or default_out, args.vision)
