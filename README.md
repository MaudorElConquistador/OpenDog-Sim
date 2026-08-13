# OpenDog: Quadruped Locomotion via Reinforcement Learning

![Quadruped walking in MuJoCo](docs/opendog.gif)

A PPO-trained locomotion controller for a quadruped robot in MuJoCo. The policy learns a
stable gait that tracks a target velocity and walks in a straight line — converging in
**~1M timesteps**.

This repository is an updated version of the training pipeline from my thesis work.
The hardware platform was built by Ryan Cruz; the simulation environment, reward design,
and training pipeline are mine.

📄 **Published:** [Springer, GISLATAM 2025](https://link.springer.com/chapter/10.1007/978-3-032-06760-9_12)
— peer-reviewed international conference.

---

## Results

| | |
|---|---|
| **Training budget** | ~1M timesteps |
| **Algorithm** | PPO (StableBaselines3) |
| **Result** | Stable, indefinite forward locomotion |
| **Simulator** | MuJoCo 3.6 |

## How it works

### Observation space

The policy observes the robot's proprioceptive state, with each component independently
scaled and the full vector clipped to bound outliers:

- **Base linear velocity** (3) and **angular velocity** (3)
- **Desired velocity** (the command the policy is asked to track)
- **Joint positions** (12), expressed *relative to a reference standing pose* rather than
  in absolute coordinates
- **Joint velocities** (12)
- **Last action** — gives the policy temporal context about its own previous output
- **Projected gravity**, derived from the base quaternion, which encodes body orientation
  without exposing the raw quaternion to the network

### Reward design

The reward is a weighted sum of positive terms and penalty terms. The design goal is not
just *forward motion* — it is forward motion that a real actuator could reproduce.

**Rewards**

| Term | Purpose |
|---|---|
| `linear_vel_tracking` | Match the commanded velocity. Tracking a *target velocity* rather than rewarding raw distance is what produces controlled walking instead of a lunge-and-fall policy. |
| `healthy` | Keep the base pose and velocities within a safe operating range, preventing early termination. |
| `diagonal_gait_reward` | Reward the diagonal trot pattern explicitly, so the policy converges on a biomechanically plausible gait rather than an arbitrary high-reward contortion. See [Known limitations](#known-limitations). |

**Costs**

| Term | Purpose |
|---|---|
| `default_joint_position` | Penalize drift away from the nominal standing pose. |
| `action_rate` | Penalize abrupt changes between consecutive actions. This keeps the motion smooth enough to be reproducible on real servos and DC motors, and allows each action to complete without jittering. |
| `y_cost` | Penalize lateral deviation, keeping the robot walking in a straight line. |

The last two are transfer-oriented: without them, PPO readily finds jittery,
high-frequency policies that score well in simulation but are physically unrealizable.

---

## Known limitations

**The diagonal gait reward is not yet effective.** Each paw has several contact points in
the current MJCF model, which makes foot-contact detection ambiguous — so the term does not
reliably distinguish a diagonal trot from other contact patterns. The robot walks stably
regardless, but the gait is not explicitly shaped as intended. I am revising the collision
geometry to produce cleaner contact signals.

---

## Project structure

```
environments/   Custom Gymnasium environments (walk, jump, turn, scaled-action)
rewards/        Reward functions, one module per locomotion task
train/          Training entry point, experimental network architectures, video recording
test/           Policy evaluation, real-time plotting
opendog/        Robot model — MJCF definitions and STL meshes
models/         Trained policy checkpoints
```

Environments and reward functions are separated per task, so adding a new locomotion
behaviour means writing one environment and one reward module without touching the
training loop.

---

## Setup

```bash
python -m venv .opendog
source .opendog/bin/activate
pip install -r requirements.txt
```

Key dependencies: `gymnasium 1.2.3`, `mujoco 3.6.0`, `stable_baselines3 2.7.1`,
`torch 2.10.0`, `tensorboard 2.21.0`.

<!-- TODO: genera el archivo con:  pip freeze > requirements.txt -->

## Usage

**Train**

```bash
python -m train.train {walk,jump} [--n_envs N] [--seed SEED]
                                  [--evaluation_frequency N] [--record_frequency N]
                                  [--duration SECONDS] [--fps FPS]
```

**Show a trained policy**

```bash
python -m test.test [locomotion]
```

**Play with model**

```bash
python -m mujoco.viewer --mjcf=opendog/walking_scene.xml
```


**Monitor training**

```bash
tensorboard --logdir ppo_robot_tensorboard
```

---

## Status

`walk` is trained and stable. `jump`, `turn`, and scaled-action environments are
implemented and in progress.
