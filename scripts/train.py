"""Train a MaskablePPO agent.

    python scripts/train.py --rom red.gb --states states/battles --envs 8 --steps 300000
    tensorboard --logdir runs
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sb3_contrib import MaskablePPO  # noqa: E402
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from pbrl.env import RedBattleEnv  # noqa: E402


def make_env(rom, states, seed):
    def _f():
        env = Monitor(RedBattleEnv(rom, states), info_keywords=("outcome",))
        env.reset(seed=seed)
        return env
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--states", required=True, help="training battle states")
    ap.add_argument("--eval-states", help="held-out battle states (defaults to --states)")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--out", default="runs/ppo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    fns = [make_env(a.rom, a.states, a.seed + i) for i in range(a.envs)]
    venv = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)
    eval_env = DummyVecEnv([make_env(a.rom, a.eval_states or a.states, 10_000)])

    model = MaskablePPO(
        "MlpPolicy", venv,
        n_steps=256, batch_size=512, n_epochs=4,
        learning_rate=3e-4, gamma=0.95, gae_lambda=0.95,
        ent_coef=0.01, clip_range=0.2,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=a.out, seed=a.seed, verbose=1,
    )
    callbacks = [
        CheckpointCallback(save_freq=max(20_000 // a.envs, 1), save_path=a.out, name_prefix="ckpt"),
        MaskableEvalCallback(eval_env, n_eval_episodes=30, eval_freq=max(10_000 // a.envs, 1),
                             best_model_save_path=a.out, log_path=a.out, deterministic=True),
    ]
    model.learn(total_timesteps=a.steps, callback=callbacks)
    model.save(os.path.join(a.out, "final"))


if __name__ == "__main__":
    main()
