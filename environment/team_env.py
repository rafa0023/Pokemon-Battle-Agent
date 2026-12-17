"""A 3 vs 3 Pokémon battle environment where you can switch as well as attack.

You have a team of 3 Pokémon, the opponent has 3 too. Each step you pick one of
7 actions, one turn is played, and you get back the new state.

    actions 0-3   use move slot 0-3 of your active Pokémon
    actions 4-6   switch to team member 0, 1 or 2 (team order never changes)

    from environment.team_env import TeamBattleEnv

    env = TeamBattleEnv(seed=0)
    state = env.reset()                       # numpy array of 64 numbers
    done = False
    while not done:
        legal = env.legal_actions()           # 7 True/False values
        action = ...                          # your agent picks a legal action 0-6
        state, reward, done, info = env.step(action)
    print(info["result"])                     # "won", "lost" or "draw"

Rules, as in the game:
  * A switch happens before any attack, then the opponent attacks the Pokémon that
    came in (so a switch costs you a free hit).
  * When your Pokémon faints you must send in another one: on that step only the
    switch actions are legal ("forced switch") and no turn is played.
  * You can't switch to the Pokémon already out or to a fainted one, and not while
    your Pokémon is recharging (Hyper Beam) or charging a two-turn move.
  * The opponent is a trainer: it uses the game's trainer AI to pick moves and sends
    in its next Pokémon when one faints (it never switches by choice).

Reward: +1 when you win (all 3 opponents fainted), -1 when you lose, 0 otherwise
(0 too for a draw after max_turns turns).

The state (env.n_inputs = 64 numbers, all between 0 and 1):
    [0:15]   your active Pokémon's types     (one-hot over the 15 types in TYPES)
    [15:30]  enemy active Pokémon's types    (one-hot)
    [30:34]  your HP fraction, enemy HP fraction, your level / 100, enemy level / 100
    [34:50]  your 4 moves, 4 numbers each: power / 200, effectiveness vs enemy / 4, usable
             (as in the 1v1 SimpleBattleEnv), and score: power x effectiveness / 400
             (capped at 1). The score is the product the "strongest move" rule uses; a
             small network has a hard time learning to multiply two inputs by itself.
    [50:62]  your 3 team members, 4 numbers each:
             HP fraction (0 = fainted), 1 if it is the one out now,
             attack:  its best move's power x effectiveness vs the enemy out now, / 400
                      (capped at 1),
             danger:  how well the enemy's types hit it (best of the enemy's types) / 4
    [62]     enemy Pokémon still standing / 3
    [63]     1 if this is a forced switch (your Pokémon just fainted), else 0
Call env.state_names() to get a name for each number.
"""
from __future__ import annotations

import random
from typing import List, Optional

import numpy as np

from .gen1_data import MOVES
from .sim.mechanics import Battle, Mon, type_mult
from .sim.scenarios import ScenarioPool, enemy_choice, moves_at_level, random_dvs
from .simple_env import N_TYPES, TYPES, _TYPE_POS

TEAM_SIZE = 3
N_MOVES = 4
N_ACTIONS = N_MOVES + TEAM_SIZE                               # 7
N_INPUTS = 2 * N_TYPES + 4 + 4 * N_MOVES + 4 * TEAM_SIZE + 2  # 64
SWITCH = N_MOVES     # action SWITCH + i means "switch to team member i"


def move_score(move: int, defender) -> float:
    """power x type effectiveness of a move against a Pokémon (0 for empty / status moves)."""
    if not move:
        return 0.0
    _, _, power, mtype, _, _ = MOVES[move]
    return power * type_mult(mtype, defender.types)


def best_attack(mon, defender) -> float:
    """The best power x effectiveness among `mon`'s moves that still have PP."""
    return max([move_score(m, defender) for m, pp in zip(mon.moves, mon.pp) if pp > 0] + [0.0])


def danger(mon, attacker) -> float:
    """How well `attacker`'s types hit `mon`: 0, 0.25, 0.5, 1, 2 or 4."""
    return max(type_mult(t, mon.types) for t in attacker.types)


class TeamBattleEnv:
    """3 vs 3 trainer battles with switching.

    split:     "train" (default) or "test". Opponent teams are built from the wild
               Pokémon of the split's routes; the test split uses routes (8, 9, 24, 25)
               the train split never shows.
    max_level: highest opponent level (default 25).
    max_turns: a battle that lasts longer ends as a draw (default 100).
    seed:      set it to get the same sequence of battles every run.
    """

    n_inputs = N_INPUTS
    n_actions = N_ACTIONS

    def __init__(self, split: str = "train", max_level: int = 25, max_turns: int = 100,
                 seed: Optional[int] = None):
        self.pool = ScenarioPool(split, max_level=max_level, trainer_frac=0.0)
        self.encounters = [e for m in sorted(self.pool.wild) for e in self.pool.wild[m]]
        self.max_turns = max_turns
        self.rng = random.Random(seed)                # battle randomness
        # Teams come from their own random generator, so with the same seed every
        # player faces exactly the same sequence of teams (a fair comparison).
        self.team_rng = random.Random(None if seed is None else seed + 1)
        self.battle: Optional[Battle] = None
        self.turn = 0
        self._result = None
        self.description = ""

    # ------------------------------------------------------------------ main API
    def _make_teams(self):
        enemy = []
        for _ in range(TEAM_SIZE):
            lv, sp = self.team_rng.choice(self.encounters)
            enemy.append(Mon(sp, lv, moves_at_level(sp, lv), random_dvs(self.team_rng)))
        mine = []
        for foe in enemy:   # each of yours is about as strong as one of theirs
            sp = self.team_rng.choice(self.pool.own_species)
            lv = max(2, foe.level + self.team_rng.randint(-1, 3))
            mine.append(Mon(sp, lv, moves_at_level(sp, lv), random_dvs(self.team_rng)))
        return mine, enemy

    def reset(self) -> np.ndarray:
        """Start a new random battle and return its state."""
        mine, enemy = self._make_teams()
        self.battle = Battle(mine, enemy, wild=False, rng=self.rng, player_picks_replacement=True)
        self.turn = 0
        self._result = None
        names = lambda team: ", ".join(f"{m.species} L{m.level}" for m in team)  # noqa: E731
        self.description = f"[{names(mine)}] vs [{names(enemy)}]"
        return self.get_state()

    def step(self, action: int):
        """Play action 0-6. Returns (state, reward, done, info).

        info has "result" ("won", "lost", "draw" or None while the battle goes on),
        "turn", and "switched" (True if the action was a switch).
        """
        if self.battle is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("battle is over, call reset()")
        action = int(action)
        if not 0 <= action < N_ACTIONS or not self.legal_actions()[action]:
            raise ValueError(f"action {action} is not legal now; legal: {self.legal_actions()}")

        b = self.battle
        if b.needs_replacement:              # forced switch: no turn is played
            b.replace(action - SWITCH)
        else:
            enemy_move = enemy_choice(b, self.rng)
            if action >= SWITCH:
                b.switch_turn(action - SWITCH, enemy_move)
            else:
                b.turn(action, enemy_move)
            self.turn += 1

        result, reward = None, 0.0
        if b.ended == "won":
            result, reward = "won", 1.0
        elif b.ended == "lost":
            result, reward = "lost", -1.0
        elif b.ended == "ended" or self.turn >= self.max_turns:
            result = "draw"
        self._result = result
        info = {"result": result, "turn": self.turn, "switched": action >= SWITCH}
        return self.get_state(), reward, result is not None, info

    def legal_actions(self) -> np.ndarray:
        """Boolean array of length 7: which actions you may pick right now."""
        b = self.battle
        side = b.sides[0]
        mask = np.zeros(N_ACTIONS, dtype=bool)
        can_switch = [i != side.active and not m.fainted for i, m in enumerate(side.party)]
        if b.needs_replacement:
            mask[SWITCH:] = can_switch
            return mask
        usable = b.usable_moves(0)
        mask[usable] = True
        if not usable or side.vol.charging:      # Struggle, or a two-turn move continues:
            mask[:N_MOVES] = True                # any move slot does the same thing
        if not (side.vol.recharge or side.vol.charging):
            mask[SWITCH:] = can_switch
        return mask

    # ------------------------------------------------------------------ state
    @property
    def me(self):
        return self.battle.sides[0].mon

    @property
    def enemy(self):
        return self.battle.sides[1].mon

    @property
    def team(self):
        return self.battle.sides[0].party

    @property
    def enemy_team(self):
        return self.battle.sides[1].party

    @property
    def done(self) -> bool:
        return self._result is not None

    @property
    def forced_switch(self) -> bool:
        return self.battle.needs_replacement

    def team_hp(self):
        """(your team's HP, enemy team's HP), each the average HP fraction of its
        3 Pokémon (1 = everyone at full HP, 0 = everyone fainted)."""
        avg = lambda team: sum(m.hp / m.max_hp for m in team) / len(team)  # noqa: E731
        return avg(self.team), avg(self.enemy_team)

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
                x[i + 3] = min(1.0, move_score(mv, en) / 400)
            i += 4
        active = self.battle.sides[0].active
        for k, mon in enumerate(self.team):
            x[i] = mon.hp / mon.max_hp
            x[i + 1] = 1.0 if k == active else 0.0
            x[i + 2] = min(1.0, best_attack(mon, en) / 400)
            x[i + 3] = danger(mon, en) / 4
            i += 4
        x[i] = sum(not m.fainted for m in self.enemy_team) / TEAM_SIZE
        x[i + 1] = 1.0 if self.forced_switch else 0.0
        return x

    @staticmethod
    def state_names() -> List[str]:
        names = [f"my_type_{t}" for t in TYPES] + [f"enemy_type_{t}" for t in TYPES]
        names += ["my_hp", "enemy_hp", "my_level", "enemy_level"]
        for s in range(N_MOVES):
            names += [f"move{s}_power", f"move{s}_effectiveness", f"move{s}_usable",
                      f"move{s}_score"]
        for k in range(TEAM_SIZE):
            names += [f"team{k}_hp", f"team{k}_active", f"team{k}_attack", f"team{k}_danger"]
        names += ["enemies_left", "forced_switch"]
        return names

    def action_names(self) -> List[str]:
        moves = [MOVES[m][0] if m else "-" for m in self.me.moves]
        return moves + [f"switch to {m.species}" for m in self.team]

    def render(self) -> str:
        """One-line text description of the current turn."""
        def mon(m, out):
            return f"{'*' if out else ''}{m.species} {m.hp}/{m.max_hp}"
        side0, side1 = self.battle.sides
        mine = ", ".join(mon(m, k == side0.active) for k, m in enumerate(self.team))
        theirs = ", ".join(mon(m, k == side1.active) for k, m in enumerate(self.enemy_team))
        extra = " (forced switch)" if self.forced_switch else ""
        return f"turn {self.turn}{extra}: [{mine}] vs [{theirs}]"


# ---------------------------------------------------------------------- baselines
def random_action(env: TeamBattleEnv) -> int:
    """Baseline 1: a random legal action (moves and switches alike)."""
    return int(env.rng.choice(np.flatnonzero(env.legal_actions())))


def _strongest_move_slot(env: TeamBattleEnv) -> int:
    legal = env.legal_actions()[:N_MOVES]
    scores = [move_score(m, env.enemy) if legal[s] and m else -1.0
              for s, m in enumerate(env.me.moves)]
    return int(np.argmax(scores))


def strongest_move(env: TeamBattleEnv) -> int:
    """Baseline 2: the legal move with the highest power x effectiveness. Never switches
    by choice; after a faint it sends in the next healthy Pokémon in team order (what the
    1v1 env and the game's default cursor do)."""
    legal = env.legal_actions()
    if env.forced_switch:
        return int(np.flatnonzero(legal)[0])
    return _strongest_move_slot(env)


def _matchup(mon, enemy) -> float:
    """How good `mon` looks against `enemy`: its best attack, lowered when the enemy's
    types hit it hard, scaled by its HP."""
    return best_attack(mon, enemy) / max(danger(mon, enemy), 0.5) * (mon.hp / mon.max_hp)


def smart_switcher(env: TeamBattleEnv) -> int:
    """Baseline 3: strongest move, plus sensible switching.

    * After a faint, send in the team member with the best matchup against the enemy.
    * Switch by choice only when the active Pokémon can barely hurt the enemy (its best
      power x effectiveness is below 20, e.g. only status moves or a type immunity) and a
      team member with at least half its HP has a much better matchup (3x).
      Switching costs a free enemy hit, so switching more often than this did worse.
    * Otherwise use the strongest move.
    """
    legal = env.legal_actions()
    options = [k for k in range(TEAM_SIZE) if legal[SWITCH + k]]
    if env.forced_switch:
        best = max(options, key=lambda k: _matchup(env.team[k], env.enemy))
        return SWITCH + best
    me, en = env.me, env.enemy
    if options and best_attack(me, en) < 20:
        healthy = [k for k in options if env.team[k].hp >= env.team[k].max_hp / 2]
        if healthy:
            best = max(healthy, key=lambda k: _matchup(env.team[k], en))
            if _matchup(env.team[best], en) > 3 * _matchup(me, en):
                return SWITCH + best
    return _strongest_move_slot(env)


def win_rate(env: TeamBattleEnv, choose_action, battles: int = 1000) -> float:
    """Play `battles` battles with `choose_action(env) -> int`; return the fraction won."""
    wins = 0
    for _ in range(battles):
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(choose_action(env))
        wins += info["result"] == "won"
    return wins / battles
