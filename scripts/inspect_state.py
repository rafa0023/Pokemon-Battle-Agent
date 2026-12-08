"""Load a save state and print what the agent would see. Day-1 sanity check.

    python scripts/inspect_state.py --rom red.gb --state states/battles/route1_000.state
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pbrl import ram  # noqa: E402
from pbrl.driver import at_battle_menu, at_move_menu, at_party_menu  # noqa: E402
from pbrl.emulator import make_emulator  # noqa: E402
from pbrl.features import action_mask, encode  # noqa: E402
from pbrl.gen1_data import MOVES, TYPE_IDS  # noqa: E402

TYPE_NAMES = {v: k for k, v in TYPE_IDS.items()}


def describe(m):
    types = "/".join(dict.fromkeys(TYPE_NAMES.get(t, f"?{t}") for t in m.types))
    moves = [f"{MOVES[i][0]}({MOVES[i][2]} {TYPE_NAMES[MOVES[i][3]]}, pp {p})"
             for i, p in zip(m.moves, m.pp) if i]
    return f"species#{m.species} L{m.level} {m.hp}/{m.max_hp} HP {types} status={m.status:#x}\n    moves: {moves}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--state", required=True)
    a = ap.parse_args()
    emu = make_emulator(a.rom)
    emu.load_state(a.state)
    print("in battle:", emu.read_u8(ram.W_IS_IN_BATTLE))
    print("battle menu:", at_battle_menu(emu), "move menu:", at_move_menu(emu),
          "party menu:", at_party_menu(emu))
    s = ram.read_battle_state(emu)
    print("player:", describe(s.player))
    print("enemy: ", describe(s.enemy))
    print("party HP:", s.party_hp, "enemy party HP:", s.enemy_party_hp)
    print("mask:", action_mask(s), "obs dim:", encode(s).shape)
    emu.get_screen().save("inspect.png")
    print("screenshot -> inspect.png")


if __name__ == "__main__":
    main()
