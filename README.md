# Pokémon battle agent

A project to build a neural network that learns to battle in Pokémon Red through
reinforcement learning. **This branch (`main`) holds the battle simulator and the
game interface. The RL part is still to be built.** An earlier RL draft (Gym
envs, observation encoding, reward, PPO training) is kept on the
[`rl-experiments`](../../tree/rl-experiments) branch for reference.

## Gen 1 battle simulator (`pbrl/sim/`)

A Python re-implementation of Pokémon Red/Blue battles, so the agent can train without a ROM.
All data is generated from [pret/pokered](https://github.com/pret/pokered):

- 151 species: base stats, types, level-up learnsets (`pbrl/sim_data.py`, from `tools/gen_sim_data.py`)
- 165 moves with power, type, accuracy, PP and effect, plus the Gen 1 type chart (`pbrl/gen1_data.py`, from `tools/gen_data.py`)
- Wild encounter tables for 55 maps and 391 trainer parties

Mechanics (`pbrl/sim/mechanics.py`): the Gen 1 stat formula with DVs, the damage formula
(random 217–255, 997 cap, >255 stat scaling), STAB, dual-type effectiveness, the
physical/special split by type, crits from base Speed (high-crit moves ×8, crits ignore stat
stages), the Gen 1 stage table, accuracy with the 1/256 miss, sleep/freeze/paralysis/burn/poison/
Toxic/confusion/flinch, side-effect chances and type immunities, multi-hit, recoil, drain, OHKO,
fixed-damage moves, Recover/Rest, Reflect/Light Screen, Hyper Beam recharge, two-turn moves,
Leech Seed, Explosion, Haze, Quick Attack priority and Struggle. A few rare moves are simplified;
the module docstring lists them.

Matchups (`pbrl/sim/scenarios.py`): random wild or trainer opponents up to a level cap, with
movesets built by the game's own rule (last four moves learned). Your side is 1–3 Pokémon at a
similar level. Wild opponents pick moves at random, trainers use the game's AI modifiers. A
`train`/`test` split holds out Routes 8, 9, 24, 25 and the Lass, Hiker, Brock, Misty and Rocket
classes so generalization can be measured.

```python
import random
from pbrl.sim.mechanics import Battle
from pbrl.sim.scenarios import ScenarioPool, enemy_choice

rng = random.Random(0)
player, enemy, wild, desc = ScenarioPool("train").sample(rng)
battle = Battle(player, enemy, wild, rng)
while not battle.ended:
    battle.turn(0, enemy_choice(battle, rng))   # your move slot, enemy move slot
print(desc, "->", battle.ended)                  # "won", "lost" or "ended"
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python scripts/sim_battle.py          # play a simulated battle in the terminal
python scripts/sim_battle.py --auto   # watch a random one
```

## Real game interface (for the final demo)

The real game runs in [NousResearch/pokemon-agent](https://github.com/NousResearch/pokemon-agent)'s
headless PyBoy emulator. You need your own Pokémon Red ROM (`red.gb`, English). It is not
included and must never be committed.

| File | What it does |
|---|---|
| `pbrl/ram.py` | Reads the battle state from RAM (`wBattleMon` / `wEnemyMon`, stat stages, party HP) |
| `pbrl/driver.py` | Turns "use move N" into button presses and runs the game to the next decision |
| `pbrl/emulator.py` | Creates the emulator, fast frame stepping |
| `scripts/play.py` | Play in a window; closing it saves a state |
| `scripts/capture_battles.py` | Builds battle-start states from a state standing in grass or facing a trainer |
| `scripts/inspect_state.py` | Prints the battle state read from a save state |

Making battle states:

1. `python scripts/play.py --rom red.gb --out states/start/route1_grass.state`: arrows move,
   `A` is A, `S` is B, `Enter` is Start, hold `Space` to fast-forward. In OPTION set TEXT SPEED
   FAST and BATTLE ANIMATION OFF. Walk into tall grass and close the window.
2. `python scripts/capture_battles.py --rom red.gb --start states/start/route1_grass.state --out states/battles --prefix route1 --count 50`
3. `python scripts/inspect_state.py --rom red.gb --state states/battles/route1_000.state`

The emulator driver hasn't been run on the real ROM yet, so expect to fix it before the demo.

## Schedule (due Tue Dec 15)

| Day | Goal |
|---|---|
| Tue Dec 8 | Simulator and real-game interface ✅ |
| Wed Dec 9 – Sat Dec 12 | Build and train the RL agent together |
| Sun Dec 13 | ROM demo: battle states, run the agent in the real game |
| Mon Dec 14 | Write-up and demo video |
| Tue Dec 15 | Buffer, submit |
