# Active Vision DQN for Atari

A Deep Q-Network that plays Atari games (Pong by default) while only seeing part of the screen at a time. On every step the agent picks two actions:

- a **natural action**, the normal game input (e.g. up or down in Pong)
- a **visual action**, which moves a 50×50 "focal window" over the 84×84 frame (left, right, up, down or stay still). Everything outside the window is masked to black.

So the agent has to learn where to look as well as how to play. Background and results are in the blog post: [Playing Atari games with deep reinforcement learning and attention](https://medium.com/@colombeexauce/playing-atari-games-with-deep-reinforcement-learning-and-attention-d83312fe4f29).

The DQN part follows [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) and [Human-level control through deep reinforcement learning](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf). The base code is inspired by [raillab/dqn](https://github.com/raillab/dqn).

## Results
### Visual actions
![Visual actions: the focal window moves over the frame while the game plays](results/visual_actions.gif)

*Left: the game, with the 50×50 focal window highlighted. Right: the masked 84×84 frame the network actually receives. In this illustration, the visual actions are random rather than learned. Regenerate it with `python results/visual_actions_gif.py`.*

## How it works

### Observation pipeline ([dqn/wrappers.py](dqn/wrappers.py))
Standard DeepMind Atari preprocessing: no-op resets, frame skip 4 with max-pooling, one life per episode, fire on reset, reward clipping, and a stack of the last 4 frames. `WarpFrame` converts each frame to 84×84 grayscale, and then `ActiveVision.warp_frame` applies the focal-window mask. The focal point starts at the center of the frame and moves 4 px per visual action. It cannot leave the frame.

### Network ([dqn/model_active_vision.py](dqn/model_active_vision.py))
`ActiveDQN` uses one shared convolutional torso and two heads:

| Part | Layers |
|---|---|
| Input | 4 × 84 × 84 (last 4 masked frames) |
| Conv torso | 32 8×8 filters, stride 4, then 64 4×4, stride 2, then 64 3×3, stride 1 (ReLU) |
| Natural head | FC 512, then one output per game action |
| Visual head | FC 512, then 5 outputs (L, R, U, D, stay) |

### Learning ([dqn/agent.py](dqn/agent.py), [dqn/replay_buffer.py](dqn/replay_buffer.py))
- Both heads are trained with Double DQN, a target network and a Huber loss.
- A visual action only pays off one step later, once the agent sees the new view. So the replay buffer holds each transition back until the next reward is known. The visual Q-value target is `next_reward + γ · max Q_v(s')`. The natural target is the usual `reward + γ · max Q(s')`.
- The loss is computed on the sum `Q(s,a) + Q_v(s,v)`.
- Each head picks its own action ε-greedily, with ε decaying linearly from 1.0 to 0.01 over the first 10% of steps.

### Hyperparameters
Set in `hyper_params` in [train_atari.py](train_atari.py): RMSProp with lr 1e-4, γ 0.99, batch size 32, replay buffer of 5,000, learning starts after 10k steps, target network updated every 1k steps, 1M steps in total.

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

Train from scratch (on Pong by default):
```bash
python train_atari.py
```

Every 10 episodes, the script prints the mean reward over the last 100 episodes and saves `checkpoint.pth` and `rewards_per_episode.csv`. A video of every 50th episode is written to `video/`.

Options:

| Flag | Meaning |
|---|---|
| `--load-checkpoint-file PATH` | Start from saved weights (ε then starts at 0.01) |
| `--env ID` | Other Atari game, e.g. `BreakoutNoFrameskip-v4` (it must be a `NoFrameskip` variant and have a FIRE action) |
| `--num-steps N` | Total number of environment steps (default 1,000,000) |
| `--visual-action {0..4}` | Fix the visual action instead of learning it (0=L 1=R 2=U 3=D 4=stay). `4` keeps the window still in the center, which gives a fixed-crop baseline |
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
dqn/model_active_vision.py   ActiveDQN: shared torso + natural/visual heads
dqn/model_nature.py          plain Nature DQN (not used by the agent)
dqn/model_neurips.py         plain NeurIPS 2013 DQN (not used by the agent)
dqn/replay_buffer.py         experience replay with delayed next reward
dqn/wrappers.py              Atari preprocessing + ActiveVision focal mask
results/results.py           plot rewards per episode
```
