import os
from argparse import ArgumentParser
from datetime import datetime

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecNormalize,
    sync_envs_normalization,
)

from environments.WalkEnvironment import WalkEnvironmentV0
from environments.ScaleActionEnvironment import ScaleActionWrapper
from .VideoRecorder import VideoRecorderCallback


ROLLOUT_METRICS = ("x_position", "y_position", "distance_from_origin", "patterns_matches")
EVAL_METRICS = ROLLOUT_METRICS
VECNORMALIZE_FILENAME = "vecnormalize.pkl"


class CustomLoggingCallback(BaseCallback):
    def __init__(self, log_interval=100, verbose=0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.custom_metrics = {k: [] for k in ROLLOUT_METRICS}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            for key, buffer in self.custom_metrics.items():
                if key in info:
                    buffer.append(info[key])

        if self.n_calls % self.log_interval == 0:
            for metric, values in self.custom_metrics.items():
                if values:
                    self.logger.record(f"custom/{metric}", float(np.mean(values)))
                    values.clear()
        return True


class CustomEvalCallback(EvalCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_metrics = {k: [] for k in EVAL_METRICS}

    def _log_success_callback(self, locals_, globals_) -> None:
        super()._log_success_callback(locals_, globals_)
        info = locals_["info"]
        for key, buffer in self._eval_metrics.items():
            if key in info:
                buffer.append(info[key])

    def _on_step(self) -> bool:
        triggered = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        previous_best = self.best_mean_reward
        result = super()._on_step()

        if triggered:
            for metric, values in self._eval_metrics.items():
                if values:
                    self.logger.record(f"eval/{metric}", float(np.mean(values)))
                    values.clear()
            self.logger.dump(self.num_timesteps)

            if self.best_model_save_path is not None and self.best_mean_reward > previous_best:
                vec_normalize = self.model.get_vec_normalize_env()
                if vec_normalize is not None:
                    vec_normalize.save(
                        os.path.join(self.best_model_save_path, VECNORMALIZE_FILENAME)
                    )

        return result


class SyncNormalizationCallback(BaseCallback):
    def __init__(self, target_env, sync_freq, verbose=0):
        super().__init__(verbose)
        self.target_env = target_env
        self.sync_freq = max(int(sync_freq), 1)

    def _on_step(self) -> bool:
        if self.n_calls % self.sync_freq == 0:
            sync_envs_normalization(self.training_env, self.target_env)
        return True


def make_raw_vec_env(motion, n_envs, seed, render_mode=None, use_subproc=True, monitor_kwargs=None):
    base_env_class = WalkEnvironmentV0

    def make_env_fn():
        env = base_env_class(render_mode=render_mode)
        env = ScaleActionWrapper(env)
        return env

    vec_env_cls = SubprocVecEnv if (use_subproc and n_envs > 1) else DummyVecEnv

    return make_vec_env(
        make_env_fn,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=vec_env_cls,
        monitor_kwargs=monitor_kwargs or {},
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("motion", choices=["walk", "jump"])
    parser.add_argument("--evaluation_frequency", type=int, default=100000)
    parser.add_argument("--record_frequency", type=int, default=100000)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--n_envs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total_timesteps", type=int, default=1000000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--subproc", action="store_true", default=True)
    parser.add_argument("--no_subproc", dest="subproc", action="store_false")
    args = parser.parse_args()

    torch.set_num_threads(1)

    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_dir = f"./ppo_robot_tensorboard/{args.motion}_{current_time}/"
    video_output_dir = f"./videos/{args.motion}/"
    model_output_dir = f"./models/{args.motion}/"
    best_model_dir = os.path.join(model_output_dir, "best_model")
    final_vecnormalize_path = os.path.join(model_output_dir, VECNORMALIZE_FILENAME)
    best_vecnormalize_path = os.path.join(best_model_dir, VECNORMALIZE_FILENAME)
    os.makedirs(video_output_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    monitor_kwargs = {"info_keywords": ROLLOUT_METRICS}

    vec_env = make_raw_vec_env(
        args.motion,
        n_envs=args.n_envs,
        seed=args.seed,
        render_mode=None,
        use_subproc=args.subproc,
        monitor_kwargs=monitor_kwargs,
    )
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    eval_env = make_raw_vec_env(
        args.motion,
        n_envs=1,
        seed=args.seed + 1000,
        render_mode=None,
        use_subproc=False,
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
        training=False,
    )

    record_env = make_raw_vec_env(
        args.motion,
        n_envs=1,
        seed=args.seed + 2000,
        render_mode="rgb_array",
        use_subproc=False,
    )
    record_env = VecNormalize(
        record_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
        training=False,
    )

    eval_freq = max(args.evaluation_frequency // args.n_envs, 1)
    record_freq = max(args.record_frequency // args.n_envs, 1)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=2048,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        vf_coef=0.5,
        clip_range=0.2,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.ELU,
            log_std_init=-1.0,
            ortho_init=True,
        ),
        tensorboard_log=tensorboard_dir,
        seed=args.seed,
        device=args.device,
    )

    custom_log_callback = CustomLoggingCallback(log_interval=100)

    sync_record_callback = SyncNormalizationCallback(
        target_env=record_env,
        sync_freq=record_freq,
    )

    video_callback = VideoRecorderCallback(
        environment=record_env,
        save_frequency=record_freq,
        save_path=video_output_dir,
        env_id=args.motion,
        fps=args.fps,
        duration=args.duration,
    )

    eval_callback = CustomEvalCallback(
        eval_env=eval_env,
        best_model_save_path=best_model_dir,
        log_path=best_model_dir,
        eval_freq=eval_freq,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1,
    )

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=[custom_log_callback, sync_record_callback, video_callback, eval_callback],
            progress_bar=True,
        )
    except (Exception, KeyboardInterrupt) as e:
        print("Training interrupted or encountered an error:", repr(e))
    finally:
        model.save(os.path.join(model_output_dir, f"{args.motion}_{model.num_timesteps}"))
        vec_env.save(final_vecnormalize_path)
        for env in (vec_env, eval_env, record_env):
            if env is not None:
                env.close()

    print(f"Videos saved to {video_output_dir}")
    print(f"Best model saved to {best_model_dir}")
    print(f"Best VecNormalize stats saved to {best_vecnormalize_path}")
    print(f"Final VecNormalize stats saved to {final_vecnormalize_path}")
