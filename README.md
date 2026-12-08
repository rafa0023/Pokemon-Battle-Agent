# Pokémon battle agent

A neural network that learns to battle in Pokémon Red through reinforcement learning.
Each step of a battle the agent sees the battle state (types, HP, levels, moves with
type and power), picks a move, and is rewarded by how the turn went.

The game runs in [NousResearch/pokemon-agent](https://github.com/NousResearch/pokemon-agent)'s
headless PyBoy emulator, used in-process for speed. Battle state is read straight from RAM
using addresses from [pret/pokered](https://github.com/pret/pokered).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # runs without a ROM
```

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

## Baselines, training, evaluation

```bash
python scripts/evaluate.py --rom red.gb --states states/battles --policy random --episodes 200
python scripts/evaluate.py --rom red.gb --states states/battles --policy greedy --episodes 200
python scripts/train.py    --rom red.gb --states states/battles --eval-states states/heldout --envs 8 --steps 300000
python scripts/evaluate.py --rom red.gb --states states/heldout --model runs/ppo/best_model.zip
tensorboard --logdir runs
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
| Training | `scripts/train.py` | MaskablePPO (sb3-contrib), MLP 256×256 |

**Reward per turn:** (enemy HP fraction lost) − (own HP fraction lost) − 0.01, plus +1 for a win and −1 for a loss.

**Out of scope for v1:** switching, items, running. If our active mon faints, the driver sends
out the first healthy party member.

## 7-day schedule (due Tue Dec 15)

| Day | Goal | Done when |
|---|---|---|
| Tue Dec 8 | Scaffold: RAM reader, driver, env, baselines, PPO script, tests | `pytest` passes ✅ |
| Wed Dec 9 | ROM + first start states; check the driver on the real game | `inspect_state.py` prints correct mons; random policy finishes 50 battles with no timeouts |
| Thu Dec 10 | Wild-battle pool (Route 1, 22, Viridian Forest, ~150 states) + held-out set; baselines | Random and greedy win rates recorded |
| Fri Dec 11 | First PPO run on wild battles | Training win rate rising in TensorBoard |
| Sat Dec 12 | Add trainer battles (rival, Bug Catchers, Brock); longer run; tune γ / entropy | PPO ≥ greedy on training pool |
| Sun Dec 13 | Final evaluation on held-out battles; plots; optional DQN comparison | Results table + learning curves |
| Mon Dec 14 | Write-up and demo GIF | Report draft |
| Tue Dec 15 | Buffer, submit | |

## Known risks

- The driver's "back at the menu" detection is untested on the real ROM until Day 2. If a turn
  times out, run `inspect_state.py` on a state saved at that point and check the menu bytes.
- Training on few states can memorize them: keep a held-out set from different routes.
- pokemon-agent is alpha (v0.1.0); it is pinned to a commit in `requirements.txt`.
