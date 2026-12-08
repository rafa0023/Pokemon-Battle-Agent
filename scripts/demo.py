"""Watch a trained agent battle in the real game (needs your ROM and battle states).

    python scripts/demo.py --rom red.gb --states states/battles --model runs/ppo/best_model.zip --battles 3

Opens a game window at normal speed and prints each move the agent picks.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sb3_contrib import MaskablePPO  # noqa: E402

from pbrl.env import RedBattleEnv  # noqa: E402
from pbrl.gen1_data import MOVES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--battles", type=int, default=3)
    a = ap.parse_args()
    model = MaskablePPO.load(a.model, device="cpu")
    env = RedBattleEnv(a.rom, a.states, watch=True)
    obs, info = env.reset(seed=0)
    for b in range(a.battles):
        if b:
            obs, info = env.reset()
        print(f"--- battle {b + 1}: {info['state_file']}")
        done = False
        while not done:
            act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            move = env._state.player.moves[int(act)]
            print(f"turn {env.turns + 1}: {MOVES[move][0] if move else '?'}")
            obs, r, term, trunc, info = env.step(int(act))
            done = term or trunc
        print(f"result: {info['outcome']} in {info['turns']} turns")
    env.close()


if __name__ == "__main__":
    main()
