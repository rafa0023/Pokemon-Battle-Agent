# Pokémon battle agent

A neural network that learns to battle in Pokémon Red through reinforcement learning.
Each turn the agent sees the battle state (types, HP, levels, moves with type and power),
picks a move, and is rewarded by how the turn went.

Training runs on a **Gen 1 battle simulator** (`pbrl/sim/`) built from
[pret/pokered](https://github.com/pret/pokered)'s data: real base stats, learnsets, moves,
type chart, wild encounter tables and trainer parties, with the Gen 1 damage formula,
crits, status and stat stages. No ROM is needed to train.

For the final demo, the same trained policy runs in the real game through
[NousResearch/pokemon-agent](https://github.com/NousResearch/pokemon-agent)'s headless PyBoy
emulator (`pbrl/env.py`). Both environments produce the same observations, action masks
and rewards, so a model trained on one runs on the other.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # runs without a ROM
```

## Train on the simulator

```bash
python scripts/evaluate.py --policy random --split test --episodes 2000    # baselines
python scripts/evaluate.py --policy greedy --split test --episodes 2000
python scripts/train.py --steps 1000000 --envs 4 --out runs/ppo            # ~10k env steps/s on 4 cores
python scripts/evaluate.py --model runs/ppo/best_model.zip --split test --episodes 2000
tensorboard --logdir runs
```

Matchups are sampled from wild encounters and trainer parties up to level 25. Our side is
1 to 3 Pokémon (starters plus species catchable on those routes) at a similar level.
`--split test` uses routes and trainer classes never seen in training (Routes 8, 9, 24, 25;
Lass, Hiker, Brock, Misty, Team Rocket) to measure generalization. Wild opponents pick moves
at random; trainers use the game's own AI modifiers.

## Demo in the real game

You need your own Pokémon Red ROM (`red.gb`, English). It is not included and must never be committed.

## Making battle states

1. Play to some tall grass with your starter:
   ```bash
   python scripts/play.py --rom red.gb --out states/start/route1_grass.state
   ```
   A window opens. Arrows move, `A` is A, `S` is B, `Enter` is Start. Hold `Space` to fast-forward.
   In the game's OPTION menu set **TEXT SPEED: FAST** and **BATTLE ANIMATION: OFF**.
   Walk into tall grass, then close the window: the state is saved to `--out`.
   To continue later, add `--load states/start/route1_grass.state`.
2. Generate battle-start states from it:
   ```bash
   python scripts/capture_battles.py --rom red.gb --start states/start/route1_grass.state \
       --out states/battles --prefix route1 --count 50
   ```
   For trainers, save facing the trainer and use `--mode trainer`.
3. Check one: `python scripts/inspect_state.py --rom red.gb --state states/battles/route1_000.state`.

Then watch the trained agent play:

```bash
python scripts/demo.py --rom red.gb --states states/battles --model runs/ppo/best_model.zip --battles 3
```

## Design

| Piece | File | Notes |
|---|---|---|
| RAM reader | `pbrl/ram.py` | Reads `wBattleMon` / `wEnemyMon` (the mons on the field), stat stages, party HP |
| Move + type data | `pbrl/gen1_data.py` | Generated from pokered by `tools/gen_data.py`: 165 moves, Gen 1 type chart |
| Battle driver | `pbrl/driver.py` | "Use move N" → button presses; runs the game to the next menu or the end of battle |
| Observation | `pbrl/features.py` | 161 floats: both mons' types, HP, level, status, stat stages; per move: type, power, accuracy, PP, effectiveness vs enemy, STAB |
| Env | `pbrl/env.py` | Gymnasium env, `Discrete(4)` with action masking for empty / 0-PP slots |
| Baselines | `pbrl/policies.py` | Random legal move; greedy power × accuracy × STAB × effectiveness |
| Simulator | `pbrl/sim/mechanics.py` | Gen 1 battle engine; the docstring lists what is exact and what is simplified |
| Matchups | `pbrl/sim/scenarios.py` | Wild/trainer opponents from pokered data, train/test split, Gen 1 enemy AI |
| Sim env | `pbrl/sim/env.py` | Same spaces, masks and reward as the emulator env |
| Reward | `pbrl/reward.py` | Shared by both envs |
| Training | `scripts/train.py` | MaskablePPO (sb3-contrib), MLP 256×256, `--backend sim` (default) or `emu` |

**Reward per turn:** (enemy HP fraction lost) − (own HP fraction lost) − 0.01, plus +1 for a win and −1 for a loss.

**Out of scope for v1:** switching, items, running. If our active mon faints, the driver sends
out the first healthy party member.

## 7-day schedule (due Tue Dec 15)

| Day | Goal | Done when |
|---|---|---|
| Tue Dec 8 | Emulator wrapper, Gen 1 simulator, baselines, PPO script, tests | `pytest` passes, first PPO run matches greedy ✅ |
| Wed Dec 9 | Read through the simulator and data; run baselines and a 1M-step PPO run yourself | Your own numbers in a results table |
| Thu Dec 10 | Experiments: reward variants (no turn penalty, win/loss only), γ, network size | Learning curves for each variant |
| Fri Dec 11 | Generalization: train vs held-out split, higher `--max-level`; optional DQN comparison | Table of win rates train vs test |
| Sat Dec 12 | Long final training run; error analysis (which matchups it loses and why) | Final model + notes |
| Sun Dec 13 | Get the ROM, make battle states, run `demo.py` (fix the emulator driver if needed) | Agent plays real battles on screen |
| Mon Dec 14 | Write-up: problem, method, results, limitations; record demo video/GIF | Report draft |
| Tue Dec 15 | Buffer, submit | |

## First results (Dec 8, simulator, 2,000 battles each)

| Policy | Win rate, training battles | Win rate, held-out battles | Avg return, held-out |
|---|---|---|---|
| Random legal move | 56.6% | 45.0% | 0.00 |
| Greedy (power × accuracy × STAB × effectiveness) | 70.0% | 58.6% | 0.50 |
| MaskablePPO, 1M steps (~12 min on 4 CPU cores) | 68.0% | 58.8% | 0.48 |

PPO learns from scratch to play about as well as the hand-written greedy rule. Many matchups
are decided by levels alone, so neither gets near 100%. The Thu/Fri experiments are where to
push past greedy (longer training, reward variants, adding switching).

## Known risks

- The emulator driver ("back at the menu" detection) hasn't run on the real ROM yet. Leave a day
  for fixing it before the demo.
- The simulator simplifies some rare moves (listed in `pbrl/sim/mechanics.py`), so real-game
  win rates may differ a little from simulator win rates.
- pokemon-agent is alpha (v0.1.0); it is pinned to a commit in `requirements.txt`.
