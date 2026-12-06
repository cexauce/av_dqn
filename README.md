# Active Vision DQN for Atari

A Deep Q-Network that plays Atari games (Pong by default) while only seeing part of the screen at a time. On every step the agent picks two actions:

- a **natural action**, the normal game input (e.g. up or down in Pong)
- a **visual action**, which moves its focal point over the frame (left, right, up, down or stay still)

So the agent has to learn where to look as well as how to play. There are two kinds of sensor around the focal point:

- **`mask`**: a 50×50 window of the 84×84 frame. Everything outside the window is black.
- **`logpolar`**: a log-polar sensor on the full-resolution frame. Resolution is highest at the focal point and decreases toward the periphery, like the fovea of the eye.

Background and results are in the blog post: [Playing Atari games with deep reinforcement learning and attention](https://medium.com/@colombeexauce/playing-atari-games-with-deep-reinforcement-learning-and-attention-d83312fe4f29).

| Focal window (`--vision mask`) | Log-polar sensor (`--vision logpolar`) |
|---|---|
| ![Visual actions: the focal window moves over the frame while the game plays](results/visual_actions.gif) | ![Log-polar vision: the sensor moves over the frame while the game plays](results/logpolar_vision.gif) |

*The panels, from left to right:*
- *The game, with the field of view highlighted.*
- *Log-polar only: what the sensor perceives, mapped back onto the screen.*
- *The observation the network actually receives.*

*In these illustrations, the visual actions are random rather than learned. Regenerate them with `python results/visual_actions_gif.py [--vision logpolar]`.*

## Context

This repository is the code for the master's thesis *Playing Atari Games with Deep Q-learning and Attention* (Colombe M'boungou, Halmstad University, 2022, supervised by Volker Krueger and Onur Dikmen).

**Motivation.** A Pong frame is 210×160 RGB pixels, about 98 kB. A modern camera frame is roughly 300 times larger. Deep RL agents cope with large inputs by heavily downscaling them, but this loses detail. The question is how a DQN can handle a large input space without losing the information it needs.

**Active vision.** Öhman (2020) answers this with *active vision*. The agent's view is masked to a small window (35% of the frame), and the agent learns to move that window while it learns to play. The resulting *Myopic DQN* (**MyDQN**) agent learns two value functions:
- **Qⁿ**, for the natural (game) actions
- **Qᵛ**, for the visual actions that move the focal point

It was shown to track the most important objects in Pong, Breakout and Space Invaders in real time.

**Log-polar vision.** Log-polar imaging is a space-variant representation. Resolution is highest at the center and decreases toward the edges. It models the mapping from the retina to the visual cortex of mammals, and it is cheap to compute (Traver & Bernardino, 2010). The thesis combines the two ideas: an actionable field of view (active vision) with a log-polar resolution inside it (an efficient representation). The goal is to reduce the state space further while keeping detail where the agent looks.

**Plan of the thesis.**
1. Reproduce MyDQN, compare it with the original paper.
2. Add log-polar mapping to DQN and experiment with different sensor resolutions.
3. Combine MyDQN with the log-polar sensor, then evaluate and interpret the results.

Agents are evaluated by their average score over 100 episodes on Pong, Breakout and Space Invaders.

**Early results** (half-time report, Breakout, 10M steps, about 175,000 episodes):

| Agent | Random | DQN (Mnih et al., 2015) | MyDQN (this code) | MyDQN + DPER (Öhman, 2020) |
|---|---|---|---|---|
| Score | 1.7 | 401.2 | 12 | 50 |

MyDQN does learn, since it scores well above the random agent. It stays behind the original MyDQN, which samples experiences with Distributed Prioritized Experience Replay (7 actors), whereas this code uses uniform replay. It is far behind plain DQN, because it has to learn to play and to control its vision at the same time.

## How it works

### Observation pipeline ([dqn/wrappers.py](dqn/wrappers.py))
Standard DeepMind Atari preprocessing:
- no-op resets
- frame skip 4 with max-pooling
- one life per episode
- fire on reset
- reward clipping
- a stack of the last 4 frames

`WarpFrame` converts each frame to grayscale and passes it to the `ActiveVision` sensor. The focal point starts at the center of the frame, moves 4 px (in 84×84 coordinates) per visual action, and is kept far enough from the edges for the 50×50 window to stay inside the frame.

- **`mask`**: the frame is downscaled to 84×84, and only the 50×50 window around the focal point is kept.
- **`logpolar`**: `cv2.warpPolar` with `WARP_POLAR_LOG` samples the **full-resolution** 210×160 frame around the focal point. The result is a `size × size` image (84×84 by default):
  - rows are angles (0 to 360°)
  - columns are the logarithm of the distance to the focal point

  Pixels near the focal point keep their full detail. The periphery is sampled more and more coarsely. By default, the sensor's radius is chosen so that its disk covers the same screen area as the 50×50 window, which keeps the two sensors comparable. Translations and rotations around the focal point become shifts in this representation.

### Network ([dqn/model_active_vision.py](dqn/model_active_vision.py))
`ActiveDQN` is the MyDQN architecture: one shared convolutional torso, then a natural head that outputs Qⁿ and a vision head that outputs Qᵛ.

<p align="center"><img src="results/mydqn_architecture.png" alt="MyDQN architecture" width="300"></p>

*MyDQN architecture, from the half-time report. The code uses 3×3 filters with stride 1 in the third convolution, as in the Nature DQN, and works out the torso's output size from the input. This lets the log-polar sensor use other resolutions.*

| Part | Layers |
|---|---|
| Input | 4 × 84 × 84 (last 4 observations) |
| Conv torso | 32 8×8 filters, stride 4, then 64 4×4, stride 2, then 64 3×3, stride 1 (ReLU) |
| Natural head | FC 512, then one output per game action (Qⁿ) |
| Visual head | FC 512, then 5 outputs: L, R, U, D, stay (Qᵛ) |

### Learning ([dqn/agent.py](dqn/agent.py), [dqn/replay_buffer.py](dqn/replay_buffer.py))
- Both heads are trained with Double DQN, a target network and a Huber loss.
- A visual action only pays off one step later, once the agent sees the new view. So the replay buffer holds each transition back until the next reward is known. The visual Q-value target is `next_reward + γ · max Qᵛ(s')`. The natural target is the usual `reward + γ · max Qⁿ(s')`.
- The loss is computed on the sum `Qⁿ(s,a) + Qᵛ(s,v)`.
- Each head picks its own action ε-greedily, with ε decaying linearly from 1.0 to 0.01 over the first 10% of steps.

### Hyperparameters
Set in `hyper_params` in [train_atari.py](train_atari.py): RMSProp with lr 1e-4, γ 0.99, batch size 32, replay buffer of 5,000, learning starts after 10k steps, target network updated every 1k steps, 1M steps in total.

The Breakout results above used the hyperparameters of the active vision paper instead: Adam with lr 2.5e-4, Huber loss, batch size 32, target network updated every 2,500 updates, replay memory of 300,000.

## Installation

You need Python 3.10–3.12. ROMs no longer have to be downloaded: `ale-py` ships them.

```bash
conda create -n av_dqn python=3.11
conda activate av_dqn
pip install -r requirements.txt
```

`torch` installs with CUDA support by default. For a smaller CPU-only install, run this first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Usage

Train from scratch (on Pong, with the 50×50 window):
```bash
python train_atari.py
```

Train with the log-polar sensor, at the default 84×84 resolution or at a lower one:
```bash
python train_atari.py --vision logpolar
python train_atari.py --vision logpolar --logpolar-size 42
```

Every 10 episodes, the script prints the mean reward over the last 100 episodes and saves `checkpoint.pth` and `rewards_per_episode.csv`. A video of every 50th episode is written to `video/`.

Options:

| Flag | Meaning |
|---|---|
| `--vision {mask,logpolar}` | Sensor around the focal point (default `mask`) |
| `--logpolar-size N` | Side of the log-polar image, i.e. the number of angle and log-radius bins (default 84, minimum 36) |
| `--logpolar-radius R` | Radius of the log-polar sensor in 84×84 frame pixels (default ≈ 28.2, the same area as the 50×50 window) |
| `--load-checkpoint-file PATH` | Start from saved weights (ε then starts at 0.01). The weights must come from a run with the same sensor resolution |
| `--env ID` | Other Atari game, e.g. `BreakoutNoFrameskip-v4` (it must be a `NoFrameskip` variant and have a FIRE action) |
| `--num-steps N` | Total number of environment steps (default 1,000,000) |
| `--visual-action {0..4}` | Fix the visual action instead of learning it (0=L 1=R 2=U 3=D 4=stay). `4` keeps the focal point still in the center, which gives a fixed-crop baseline |
| `--no-video` | Do not record videos |

Quick smoke test:
```bash
python train_atari.py --num-steps 12000 --no-video
```

Plot the reward curve from a run (reads `../rewards_per_episode.csv`, so it has to be run from inside `results/`):
```bash
cd results && python results.py
```

## Project layout

```
train_atari.py               training loop and hyperparameters
dqn/agent.py                 DQN agent (acting, TD loss, target network)
dqn/model_active_vision.py   ActiveDQN (MyDQN): shared torso + natural/visual heads
dqn/model_nature.py          plain Nature DQN (not used by the agent)
dqn/model_neurips.py         plain NeurIPS 2013 DQN (not used by the agent)
dqn/replay_buffer.py         experience replay with delayed next reward
dqn/wrappers.py              Atari preprocessing + ActiveVision sensor (mask / log-polar)
results/results.py           plot rewards per episode
results/visual_actions_gif.py  make the illustration GIFs
```

## References

- V. Mnih et al. [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602). 2013.
- V. Mnih et al. [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). Nature, 2015.
- J. Öhman. Application of Deep Q-Learning for vision control on Atari environments. 2020.
- V. J. Traver and A. Bernardino. A review of log-polar imaging for visual perception in robotics. Robotics and Autonomous Systems, 2010.
- V. Mnih, N. Heess, A. Graves, K. Kavukcuoglu. [Recurrent models of visual attention](https://arxiv.org/abs/1406.6247). NeurIPS, 2014.
- D. Horgan et al. [Distributed prioritized experience replay](https://arxiv.org/abs/1803.00933). 2018.

The base code is inspired by [raillab/dqn](https://github.com/raillab/dqn).
