"""Play a battle in the Gen 1 simulator from the terminal (no ROM needed).

    python environment/scripts/sim_battle.py               # random matchup, you pick moves
    python environment/scripts/sim_battle.py --auto        # both sides pick at random
    python environment/scripts/sim_battle.py --seed 7 --split test
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from environment.gen1_data import MOVES, TYPE_IDS  # noqa: E402
from environment.sim.mechanics import Battle, type_mult  # noqa: E402
from environment.sim.scenarios import ScenarioPool, enemy_choice  # noqa: E402

TYPE_NAMES = {v: k.replace("_TYPE", "") for k, v in TYPE_IDS.items()}
STATUS = {0x08: "PSN", 0x10: "BRN", 0x20: "FRZ", 0x40: "PAR"}


def show(mon):
    st = "SLP" if mon.status & 7 else STATUS.get(mon.status & 0x78, "")
    types = "/".join(dict.fromkeys(TYPE_NAMES[t] for t in mon.types))
    return f"{mon.species} L{mon.level} [{types}] {mon.hp}/{mon.max_hp} HP {st}".rstrip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    player, enemy, wild, desc = ScenarioPool(a.split).sample(rng)
    b = Battle(player, enemy, wild, rng)
    print(f"Battle: {desc}\nYour party: " + ", ".join(show(m) for m in player))
    turn = 0
    while not b.ended and turn < 100:
        turn += 1
        me, foe = b.sides[0].mon, b.sides[1].mon
        print(f"\n-- turn {turn}: {show(me)}  vs  {show(foe)}")
        usable = b.usable_moves(0)
        for i, mv in enumerate(me.moves):
            if mv:
                name, _, power, mtype, acc, max_pp = MOVES[mv]
                eff = type_mult(mtype, foe.types)
                print(f"  {i + 1}. {name:<13} {TYPE_NAMES[mtype]:<9} pow {power:>3} acc {acc:>3} "
                      f"pp {me.pp[i]}/{max_pp} x{eff:g}")
        if not usable:
            slot = 0
        elif a.auto:
            slot = rng.choice(usable)
        else:
            while True:
                choice = input("move> ").strip()
                if choice.isdigit() and int(choice) - 1 in usable:
                    slot = int(choice) - 1
                    break
                print("pick one of", [u + 1 for u in usable])
        e_slot = enemy_choice(b, rng)
        print(f"  you: {MOVES[me.moves[slot]][0] if usable else 'STRUGGLE'} | "
              f"foe: {MOVES[foe.moves[e_slot]][0]}")
        b.turn(slot, e_slot)
    print(f"\nResult: {b.ended or 'unfinished after 100 turns'}")


if __name__ == "__main__":
    main()
