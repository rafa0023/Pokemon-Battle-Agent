"""A simple 1 vs 1 Pokémon battle environment for reinforcement learning.

One of your Pokémon fights one wild Pokémon. Each step you choose one of your
4 moves (0, 1, 2 or 3), one turn is played, and you get back the new state.

    from environment.simple_env import SimpleBattleEnv

    env = SimpleBattleEnv(seed=0)
    state = env.reset()                       # numpy array of 46 numbers
    done = False
    while not done:
        legal = env.legal_moves()             # e.g. [True, True, False, False]
        move = ...                            # your agent picks 0-3 (must be legal)
        state, reward, done, info = env.step(move)
    print(info["result"])                     # "won", "lost" or "draw"

Reward: +1 when you win, -1 when you lose, 0 on every other turn (and 0 for a draw:
the wild Pokémon fled, or the battle hit the turn limit).

The state (env.n_inputs = 46 numbers, all between 0 and 1):
    [0:15]   your Pokémon's types        (one-hot over the 15 types in TYPES)
    [15:30]  enemy Pokémon's types       (one-hot)
    [30]     your HP / your max HP
    [31]     enemy HP / enemy max HP
    [32]     your level / 100
    [33]     enemy level / 100
    then 3 numbers for each of your 4 move slots ([34:37], [37:40], [40:43], [43:46]):
             power / 200   (strongest Gen 1 move is 170, so always below 1)
             type effectiveness against the enemy / 4   (0, 0.0625 ... 1; 0.25 means normal damage)
             1 if the move can be used (exists and has PP left), else 0
An empty move slot is all zeros. Call env.state_names() to get a name for each number.

Behind the scenes the full Gen 1 simulator (environment/sim/) handles damage, accuracy,
critical hits, status conditions and the enemy's choices. You don't need to read it.
"""
from __future__ import annotations

import random
from typing import List, Optional

import numpy as np

from .gen1_data import MOVES, TYPE_IDS
from .sim.mechanics import Battle, type_mult
from .sim.scenarios import ScenarioPool, enemy_choice

TYPES = ["NORMAL", "FIGHTING", "FLYING", "POISON", "GROUND", "ROCK", "BUG", "GHOST",
         "FIRE", "WATER", "GRASS", "ELECTRIC", "PSYCHIC_TYPE", "ICE", "DRAGON"]
_TYPE_POS = {TYPE_IDS[t]: i for i, t in enumerate(TYPES)}
N_TYPES = len(TYPES)
N_MOVES = 4
N_INPUTS = 2 * N_TYPES + 4 + 3 * N_MOVES   # 46


class SimpleBattleEnv:
    """1 vs 1 wild battles.

    split:     "train" (default) or "test". The test split uses routes the train split
               never shows, to check whether your agent works on new battles.
    max_level: highest wild Pokémon level (default 25).
    max_turns: a battle that lasts longer ends as a draw (default 50).
    seed:      set it to get the same sequence of battles every run.
    """

    n_inputs = N_INPUTS
    n_actions = N_MOVES

    def __init__(self, split: str = "train", max_level: int = 25, max_turns: int = 50,
                 seed: Optional[int] = None):
        self.pool = ScenarioPool(split, max_level=max_level, trainer_frac=0.0, max_party=1)
        self.max_turns = max_turns
        self.rng = random.Random(seed)
        self.battle: Optional[Battle] = None
        self.turn = 0
        self.description = ""

    # ------------------------------------------------------------------ main API
    def reset(self) -> np.ndarray:
        """Start a new random battle and return its state."""
        player, enemy, wild, desc = self.pool.sample(self.rng)
        self.battle = Battle(player, enemy, wild, self.rng)
        self.turn = 0
        self._result = None
        self.description = f"{self.me.species} L{self.me.level} vs {desc}"
        return self.get_state()

    def step(self, move: int):
        """Use move slot `move` (0-3) for one turn.

        Returns (state, reward, done, info). info has "result" ("won", "lost",
        "draw" or None while the battle goes on) and "turn".
        """
        if self.battle is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("battle is over, call reset()")
        move = int(move)
        if not 0 <= move < N_MOVES or not self.legal_moves()[move]:
            raise ValueError(f"move {move} is not legal now; legal: {self.legal_moves()}")
        self.battle.turn(move, enemy_choice(self.battle, self.rng))
        self.turn += 1

        result = None
        reward = 0.0
        if self.battle.ended == "won":
            result, reward = "won", 1.0
        elif self.battle.ended == "lost":
            result, reward = "lost", -1.0
        elif self.battle.ended == "ended" or self.turn >= self.max_turns:
            result = "draw"
        self._result = result
        return self.get_state(), reward, result is not None, {"result": result, "turn": self.turn}

    def legal_moves(self) -> np.ndarray:
        """Boolean array of length 4: which move slots you may pick right now.
        If no move has PP left, every slot is allowed (the game uses Struggle)."""
        usable = self.battle.usable_moves(0)
        mask = np.zeros(N_MOVES, dtype=bool)
        mask[usable] = True
        if not usable:
            mask[:] = True
        return mask

    # ------------------------------------------------------------------ state
    @property
    def me(self):
        return self.battle.sides[0].mon

    @property
    def enemy(self):
        return self.battle.sides[1].mon

    @property
    def done(self) -> bool:
        return self.turn > 0 and getattr(self, "_result", None) is not None

    def get_state(self) -> np.ndarray:
        me, en = self.me, self.enemy
        x = np.zeros(N_INPUTS, dtype=np.float32)
        for t in me.types:
            x[_TYPE_POS[t]] = 1.0
        for t in en.types:
            x[N_TYPES + _TYPE_POS[t]] = 1.0
        i = 2 * N_TYPES
        x[i:i + 4] = [me.hp / me.max_hp, en.hp / en.max_hp, me.level / 100, en.level / 100]
        i += 4
        for slot in range(N_MOVES):
            mv = me.moves[slot]
            if mv:
                _, _, power, mtype, _, _ = MOVES[mv]
                x[i] = power / 200
                x[i + 1] = type_mult(mtype, en.types) / 4
                x[i + 2] = 1.0 if me.pp[slot] > 0 else 0.0
            i += 3
        return x

    @staticmethod
    def state_names() -> List[str]:
        names = [f"my_type_{t}" for t in TYPES] + [f"enemy_type_{t}" for t in TYPES]
        names += ["my_hp", "enemy_hp", "my_level", "enemy_level"]
        for s in range(N_MOVES):
            names += [f"move{s}_power", f"move{s}_effectiveness", f"move{s}_usable"]
        return names

    def move_names(self) -> List[str]:
        return [MOVES[m][0] if m else "-" for m in self.me.moves]

    def render(self) -> str:
        """One-line text description of the current turn."""
        me, en = self.me, self.enemy
        return (f"turn {self.turn}: {me.species} L{me.level} {me.hp}/{me.max_hp} HP vs "
                f"{en.species} L{en.level} {en.hp}/{en.max_hp} HP | moves {self.move_names()}")


# ---------------------------------------------------------------------- baselines
def random_move(env: SimpleBattleEnv) -> int:
    """Baseline 1: a random legal move."""
    return int(env.rng.choice(np.flatnonzero(env.legal_moves())))


def strongest_move(env: SimpleBattleEnv) -> int:
    """Baseline 2: the legal move with the highest power x type effectiveness."""
    legal = env.legal_moves()
    scores = []
    for slot, mv in enumerate(env.me.moves):
        if not legal[slot] or not mv:
            scores.append(-1.0)
        else:
            _, _, power, mtype, _, _ = MOVES[mv]
            scores.append(power * type_mult(mtype, env.enemy.types))
    return int(np.argmax(scores))


def win_rate(env: SimpleBattleEnv, choose_move, battles: int = 1000) -> float:
    """Play `battles` battles with `choose_move(env) -> int` and return the fraction won."""
    wins = 0
    for _ in range(battles):
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(choose_move(env))
        wins += info["result"] == "won"
    return wins / battles
