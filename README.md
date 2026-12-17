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
| `tests/` | The test suite |

## How to run it

**1. Set up once.** You need Python 3.9 or newer. From the top folder of the repository
(`pokemon-battle-rl/`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # optional: checks everything works
```

**2. Every time,** open a terminal in the top folder and activate the venv
(`source .venv/bin/activate`). Then use `python`, not `python3`, so you get the venv's Python.

**3. Get a trained 3v3 model.** `team_policy.npz` is not in the repository. Either copy a
saved one into the top folder, or train your own (about 10 minutes):

```bash
python -m agent.team_train         # writes team_policy.npz
```

**4. Run things.**

```bash
python -m agent.play_3v3                   # watch the trained agent play one 3v3 battle
python -m agent.play_3v3 --seed 3          # a different battle
python -m agent.play_3v3 --player smart    # watch a baseline instead (random, strongest, smart)
python -m agent.team_evaluate              # win rate against the 3 baselines
python environment/scripts/sim_battle.py   # play a battle yourself in the terminal
```

> **Common mistakes:** always run from the top folder, never from inside `agent/`, and write
> the module name without `.py` (`python -m agent.play_3v3`, not `python play_3v3.py` or
> `python -m agent.play_3v3.py`). A missing `team_policy.npz` means step 3 hasn't been done.
> Use `--model path/to/file.npz` to load a model from somewhere else.

## The 1v1 exercise

`agent/train.py` is a learning exercise: the REINFORCE training loop with 4 lines marked
`TODO` for you to fill in. Once they're done, `python -m agent.train` (1–2 minutes) should take
the test win rate from about 40% to about 50% and saves `policy.npz`.
`python -m agent.policy` shows the untrained network playing.

## Results (3v3, 5,000 battles on unseen routes)

| Player | Win rate |
|---|---|
| Random legal action | 32.7% |
| Smart switcher (heuristic) | 65.2% |
| Strongest move (never switches) | 66.7% |
| **Trained agent** | **66.4–66.9%** |

## Using the environments in your own code

```python
from environment.team_env import TeamBattleEnv   # or environment.simple_env.SimpleBattleEnv

env = TeamBattleEnv(seed=0)
state = env.reset()                    # numpy array of 64 numbers between 0 and 1
done = False
while not done:
    legal = env.legal_actions()        # numpy array of 7 True/False values
    action = int(legal.argmax())       # first legal action; 0-3 use a move, 4-6 switch
    state, reward, done, info = env.step(action)
print(info["result"])                  # "won", "lost" or "draw"
```

`env.state_names()` says what every number in the state means. Pass `split="test"` to play only
on routes held out from training. More detail is in the docstrings of each file.
