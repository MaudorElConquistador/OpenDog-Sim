import os
from argparse import ArgumentParser

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environments.ScaleActionEnvironment import ScaleActionWrapper
from environments.WalkEnvironment import WalkEnvironmentV0

from .RealTimePlotter import RealTimePlotter
from .ScaleActions import ScaleActions


VECNORMALIZE_FILENAME = "vecnormalize.pkl"


def build_env(render_mode="human"):
    env = WalkEnvironmentV0(render_mode=render_mode)
    env = ScaleActionWrapper(env)
    return env


def resolve_stats_path(motion):
    candidates = [
        os.path.join(f"./models/{motion}/best_model", VECNORMALIZE_FILENAME),
        os.path.join(f"./models/{motion}", VECNORMALIZE_FILENAME),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No se encontraron estadísticas de VecNormalize en: {candidates}"
    )


def test_model(motion, steps=5000, deterministic=True, verbose=True):
    scaler = ScaleActions()
    model_path = f"./models/{motion}/best_model/best_model"
    model = PPO.load(model_path)

    venv = DummyVecEnv([lambda: build_env("human")])
    stats_path = resolve_stats_path(motion)
    venv = VecNormalize.load(stats_path, venv)
    venv.training = False
    venv.norm_reward = False

    print(f"Modelo: {model_path}")
    print(f"Estadísticas: {stats_path}")
    print(f"Observation space del modelo: {model.policy.observation_space}")
    print(f"Observation space del entorno: {venv.observation_space}")

    plotter = RealTimePlotter()
    obs = venv.reset()

    for _ in range(steps):
        action, _states = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = venv.step(action)
        info = infos[0]

        if verbose:
            mujoco_angles = scaler.to_mujoco_radians(action[0])
            print(f"Grados en mujoco:\n{np.round(mujoco_angles, 4)}\n")

            real_angles = scaler.to_real_robot_degrees(action[0])
            print(f"Grados en robot real:\n{np.round(real_angles, 2)}\n")

        plotter.update_plots(
            force_samples=[
                info["paw_contact_forces"][4][2],
                info["paw_contact_forces"][7][2],
                info["paw_contact_forces"][10][2],
                info["paw_contact_forces"][13][2],
            ],
            velocity_samples=[info["x_velocity"]],
        )

    print("Simulación terminada.")

    venv.close()
    plotter.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("motion", choices=["walk", "jump"])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--stochastic", dest="deterministic", action="store_false", default=True)
    parser.add_argument("--quiet", dest="verbose", action="store_false", default=True)
    args = parser.parse_args()

    test_model(
        args.motion,
        steps=args.steps,
        deterministic=args.deterministic,
        verbose=args.verbose,
    )
