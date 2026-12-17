"""Build a pool of battle-start save states for training.

Start from a save state where you stand in tall grass (wild mode) or right in front of
a trainer facing them (trainer mode). The script triggers the battle, plays the intro
text, and saves a state at the FIGHT/PKMN/ITEM/RUN menu.

    python environment/scripts/capture_battles.py --rom red.gb --start states/start/route1_grass.state \
        --out states/battles --prefix route1 --count 50 --mode wild

Make start states with pokemon-agent's server (`pokemon-agent serve --rom red.gb`, play
via the dashboard or POST /action, then POST /save) or any PyBoy save. Before saving,
set Options to TEXT SPEED: FAST and BATTLE ANIMATION: OFF.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from environment import ram  # noqa: E402
from environment.driver import BattleDriver, Outcome  # noqa: E402
from environment.emulator import fast_tick, make_emulator, tap  # noqa: E402


def trigger_wild(emu, rng, max_steps=400) -> bool:
    dirs = ["up", "down", "left", "right"]
    for _ in range(max_steps):
        d = dirs[rng.integers(4)]
        tap(emu, d, hold=16, after=int(rng.integers(4, 12)))
        if emu.read_u8(ram.W_IS_IN_BATTLE):
            return True
    return False


def trigger_trainer(emu, rng, max_presses=60) -> bool:
    fast_tick(emu, int(rng.integers(0, 120)))
    for _ in range(max_presses):
        tap(emu, "a", after=20)
        if emu.read_u8(ram.W_IS_IN_BATTLE):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="battle")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--mode", choices=["wild", "trainer"], default="wild")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    emu = make_emulator(a.rom)
    driver = BattleDriver(emu)
    saved = 0
    attempts = 0
    while saved < a.count and attempts < a.count * 5:
        attempts += 1
        emu.load_state(a.start)
        fast_tick(emu, int(rng.integers(0, 300)))  # vary RNG
        ok = trigger_wild(emu, rng) if a.mode == "wild" else trigger_trainer(emu, rng)
        if not ok:
            print("no battle triggered, retrying")
            continue
        if driver.advance() is not Outcome.DECISION:
            print("battle did not reach the menu, skipping")
            continue
        s = ram.read_battle_state(emu)
        path = os.path.join(a.out, f"{a.prefix}_{saved:03d}.state")
        emu.save_state(path)
        print(f"saved {path}: enemy species#{s.enemy.species} L{s.enemy.level}")
        saved += 1
    print(f"{saved} states saved in {attempts} attempts")


if __name__ == "__main__":
    main()
