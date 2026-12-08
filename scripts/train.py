"""Train a MaskablePPO agent.

Simulator (no ROM needed):
    python scripts/train.py --steps 1000000 --envs 8
Real game:
    python scripts/train.py --backend emu --rom red.gb --states states/battles --eval-states states/heldout
Then: tensorboard --logdir runs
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


def make_env(a, seed, split):
    def _f():
        if a.backend == "sim":
            from pbrl.sim.env import SimBattleEnv
            env = SimBattleEnv(split=split, max_level=a.max_level)
        else:
            from pbrl.env import RedBattleEnv
            states = a.states if split == "train" else (a.eval_states or a.states)
            env = RedBattleEnv(a.rom, states)
        env = Monitor(env, info_keywords=("outcome",))
        env.reset(seed=seed)
        return env
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "emu"], default="sim")
    ap.add_argument("--rom")
    ap.add_argument("--states", help="emu: training battle states")
    ap.add_argument("--eval-states", help="emu: held-out battle states")
    ap.add_argument("--max-level", type=int, default=25, help="sim: highest opponent level")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--out", default="runs/ppo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    fns = [make_env(a, a.seed + i, "train") for i in range(a.envs)]
    venv = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)
    eval_env = DummyVecEnv([make_env(a, 10_000 + a.seed, "test")])

    model = MaskablePPO(
        "MlpPolicy", venv,
        n_steps=256, batch_size=512, n_epochs=4,
        learning_rate=a.lr, gamma=a.gamma, gae_lambda=0.95,
        ent_coef=a.ent_coef, clip_range=0.2,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=a.out, seed=a.seed, verbose=1,
    )
    callbacks = [
        CheckpointCallback(save_freq=max(100_000 // a.envs, 1), save_path=a.out, name_prefix="ckpt"),
        MaskableEvalCallback(eval_env, n_eval_episodes=200, eval_freq=max(50_000 // a.envs, 1),
                             best_model_save_path=a.out, log_path=a.out, deterministic=True),
    ]
    model.learn(total_timesteps=a.steps, callback=callbacks)
    model.save(os.path.join(a.out, "final"))


if __name__ == "__main__":
    main()
