"""Watch one 3v3 battle turn by turn.

By default your trained network plays a battle on the test routes (teams it never
trained on) and every turn is printed: both teams' HP, the action picked, the move
the opponent used, and the result at the end.

    python -m agent.play_3v3                          # loads team_policy.npz
    python -m agent.play_3v3 --seed 3                 # another battle
    python -m agent.play_3v3 --player smart           # watch a baseline instead
    python -m agent.play_3v3 --model my.npz --split train --battles 3

The same --seed gives the same teams for every player, so you can compare how the
network and a baseline handle the very same battle.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Optional

from environment.gen1_data import MOVES
from environment.team_env import (SWITCH, TeamBattleEnv, random_action, smart_switcher,
                                  strongest_move)

BASELINES = {
    "random": random_action,
    "strongest": strongest_move,
    "smart": smart_switcher,
}
PLAYERS = ["network", *BASELINES]


def make_player(name: str, model: str) -> Callable[[TeamBattleEnv], int]:
    """A function env -> action for `name` ("network" or one of the baselines)."""
    if name != "network":
        return BASELINES[name]
    from agent.team_evaluate import load
    net = load(model)
    return lambda env: net.best_move(env.get_state(), env.legal_actions())


def _enemy_move(before_pp, before_active, env: TeamBattleEnv) -> Optional[str]:
    """The move the opponent used this turn, from the PP it spent (None if it couldn't
    act, e.g. asleep, or its Pokémon fainted before moving)."""
    side = env.battle.sides[1]
    if side.active != before_active:
        mon = env.enemy_team[before_active]
    else:
        mon = env.enemy
    for slot, (old, new) in enumerate(zip(before_pp, mon.pp)):
        if new < old and mon.moves[slot]:
            return MOVES[mon.moves[slot]][0]
    return None


def play_battle(env: TeamBattleEnv, choose: Callable[[TeamBattleEnv], int],
                out=print) -> str:
    """Play one battle (env.reset() is called here), printing every step with `out`.
    Returns the result: "won", "lost" or "draw"."""
    env.reset()
    out(f"Battle: {env.description}")
    out(env.render())
    info = {"result": None}
    done = False
    while not done:
        forced = env.forced_switch
        action = choose(env)
        name = env.action_names()[action]
        enemy_side = env.battle.sides[1]
        before_active, before_pp = enemy_side.active, list(env.enemy.pp)

        _, _, done, info = env.step(action)

        if forced:
            out(f"  your Pokémon fainted -> you {name}")
        else:
            verb = name if action >= SWITCH else f"use {name}"
            foe = _enemy_move(before_pp, before_active, env)
            foe_txt = f", foe {env.enemy_team[before_active].species} uses {foe}" if foe else ""
            out(f"  you {verb}{foe_txt}")
        out(env.render())
    out(f"Result: {info['result']} after {env.turn} turns")
    return info["result"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Watch a 3v3 battle turn by turn.")
    parser.add_argument("--player", choices=PLAYERS, default="network",
                        help="who plays your side (default: the trained network)")
    parser.add_argument("--model", default="team_policy.npz",
                        help="saved network for --player network (default team_policy.npz)")
    parser.add_argument("--seed", type=int, default=0,
                        help="same seed = same teams and luck (default 0)")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--battles", type=int, default=1, help="how many battles to show")
    args = parser.parse_args(argv)

    if args.player == "network" and not os.path.exists(args.model):
        print(f"No saved network at {args.model}. Train one with `python -m agent.team_train`, "
              f"point to it with --model, or watch a baseline with --player smart.",
              file=sys.stderr)
        return 1

    choose = make_player(args.player, args.model)
    env = TeamBattleEnv(split=args.split, seed=args.seed)
    results = []
    for i in range(args.battles):
        if i:
            print()
        results.append(play_battle(env, choose))
    if args.battles > 1:
        print(f"\n{args.player}: won {results.count('won')} of {args.battles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
