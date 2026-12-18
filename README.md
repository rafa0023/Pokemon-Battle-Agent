# Pokémon battle agent

A small neural network that learns to win Pokémon Red/Blue battles by reinforcement learning
(REINFORCE, written in plain NumPy, no deep-learning library). It trains in a Python
re-implementation of the Gen 1 battle rules, so no game or ROM is needed.

There are two kinds of battle:

- **1 vs 1:** one of your Pokémon against a wild one; each turn you pick one of 4 moves.
- **3 vs 3:** a team of 3 against a trainer's team of 3; each turn you attack or switch.

The trained 3v3 agent wins about two battles in three on routes it never saw in training
(random play wins about one in three), level with a hand-written "use the strongest move" rule.

## What's in the repository

| Folder | What's in it |
|---|---|
| `agent/` | The networks, training and evaluation scripts |
| `environment/` | The 1v1 and 3v3 battle environments and the Gen 1 simulator (`sim/`) |

## How to run it

**Set up** You need Python 3.9 or newer. From the top folder of the repository
(`pokemon-battle-rl/`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Get a trained 3v3 model.** `team_policy.npz` is not in the repository. Either copy a
saved one into the top folder, or train your own (about 10 minutes):

```bash
python -m agent.team_train         # writes team_policy.npz
```

**How to run things.**

```bash
python -m agent.play_3v3                   # watch the trained agent play one 3v3 battle
python -m agent.play_3v3 --seed 3          # a different battle
python -m agent.play_3v3 --player smart    # watch a baseline instead (random, strongest, smart)
python -m agent.team_evaluate              # win rate against the 3 baselines
python -m agent.play_3v3 --model other.npz # load a model saved somewhere else
python environment/scripts/sim_battle.py   # play a battle yourself in the terminal
```

