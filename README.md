# Pokémon battle agent

A project to build a neural network that learns to battle in Pokémon Red through
reinforcement learning. **This branch (`main`) holds the battle simulator and the
game interface. The RL part is still to be built.** An earlier RL draft (Gym
envs, observation encoding, reward, PPO training) is kept on the
[`rl-experiments`](../../tree/rl-experiments) branch for reference.

## Layout

| Folder | What's in it |
|---|---|
| `agent/` | The neural networks, REINFORCE training and evaluation (`python -m agent.team_train`, `python -m agent.team_evaluate`, `python -m agent.play_3v3`) |
| `environment/` | Everything the agent plays in: the 1v1 and 3v3 environments, the Gen 1 battle simulator (`sim/`), the real-game interface, helper scripts (`scripts/`) and the data generators (`tools/`) |
| `tests/` | `pytest -q` from the repository root |

Run everything from the repository root.

## Simple 1 vs 1 environment (start here)

`environment/simple_env.py` is the environment your agent plays in: one of your Pokémon against
one wild Pokémon, you pick one of 4 moves each turn.

```python
from environment.simple_env import SimpleBattleEnv

env = SimpleBattleEnv(seed=0)
state = env.reset()                    # numpy array of 46 numbers
done = False
while not done:
    legal = env.legal_moves()          # e.g. [True, True, False, False]
    move = 0                           # <- your agent chooses here (a legal slot 0-3)
    state, reward, done, info = env.step(move)
print(info["result"])                  # "won", "lost" or "draw"
```

- **State (46 numbers, all 0–1):** your types and the enemy's types (one-hot, 15 each), both HP
  fractions, both levels / 100, and for each of your 4 moves: power / 200, type effectiveness
  against the enemy / 4, and whether it can be used. `env.state_names()` names every number.
- **Actions:** 0–3, one per move slot. Use `env.legal_moves()` to skip empty slots and moves with no PP.
- **Reward:** +1 for a win, −1 for a loss, 0 otherwise (a wild Pokémon fleeing, or 50 turns, is a draw).
- **Train/test:** `SimpleBattleEnv(split="test")` uses routes never seen with `split="train"`.
- **Handy extras:** `env.render()` prints the current turn, `env.move_names()` lists your moves.

Baselines to beat (`python environment/scripts/baselines.py`, 3,000 battles each):

| Player | Train routes | Test routes |
|---|---|---|
| Random legal move | 45.5% | 42.4% |
| Strongest move (power × effectiveness) | 55.9% | 55.4% |

Many 1v1 matchups are decided by level and species, so nobody wins 100%.
Use `win_rate(env, choose_move)` from the same file to score your own agent the same way.

## Your agent (`agent/`)

Built in small milestones, each one runnable on its own:

Plain NumPy only, no deep-learning library.

1. **Policy network** (`agent/policy.py`) ✅: `PolicyNet` (46 → 64 → 4, ReLU, softmax), illegal
   moves get probability 0, `choose_move` samples a move and returns the hand-written gradient
   that makes it more likely (backpropagation, checked against a numerical estimate in the
   tests), `best_move` picks the most likely move for evaluation. `python -m agent.policy` shows the
   untrained network playing a battle and scores it (about 42%, the same as random).
2. **REINFORCE training loop** (`agent/train.py`, 4 TODO lines for you): playing battles,
   evaluation and saving are written; you fill in the advantage, the baseline, the summed
   gradient and the weight update. `python -m agent.train` (1–2 minutes) should take the test
   win rate from about 40% to about 50%, and saves the network to `policy.npz`.
3. **Evaluate and tune:** `win_rate` on `split="test"` against the baselines below; try the
   learning rate, a baseline (average reward) subtracted from the reward, and the hidden size.

## 3 vs 3 team battles with switching (`environment/team_env.py`)

The next step up: both sides have 3 Pokémon and the agent can switch as well as attack.
The 1v1 environment above is unchanged.

```python
from environment.team_env import TeamBattleEnv

env = TeamBattleEnv(seed=0)
state = env.reset()                    # numpy array of 64 numbers
done = False
while not done:
    legal = env.legal_actions()        # 7 True/False values
    action = ...                       # 0-3 = use a move, 4-6 = switch to team member 0-2
    state, reward, done, info = env.step(action)
print(info["result"])                  # "won", "lost" or "draw"
```

- **Opponents:** trainer-style teams of 3 built from the wild Pokémon of the split's routes
  (test split: Routes 8, 9, 24, 25 only). They pick moves with the game's trainer AI and send in
  the next Pokémon when one faints. Each of your 3 is about the level of one of theirs.
- **Actions (7):** 4 moves, and "switch to team member 0, 1 or 2". A switch goes first and then the
  opponent attacks the Pokémon that came in, as in the game. `legal_actions()` masks the rest:
  empty or out-of-PP moves, switching to the Pokémon already out or a fainted one, and switching
  while recharging (Hyper Beam) or charging a two-turn move.
- **Forced switch:** when your Pokémon faints, the next step only allows switch actions and takes
  no turn, so the agent chooses who comes in (`env.forced_switch`, and state number 63, say so).
- **State (64 numbers, 0–1):** the 1v1 numbers (both active Pokémon's types, HP, levels, and per
  move power, effectiveness, usable) plus a *score* per move (power × effectiveness), and per
  team member: HP, whether it is out, its best attack against the enemy out now, and how well
  the enemy's types hit it; then enemies left and the forced-switch flag. `env.state_names()`.
- **Reward:** +1 win, −1 loss, 0 otherwise (draw after 100 turns).
- The simulator got two small additions for this: `Battle.switch_turn()` (a turn where you switch)
  and `player_picks_replacement=True` with `Battle.replace()` (you choose after a faint).

Baselines (in `environment/team_env.py`): `random_action` (any legal action, switches included),
`strongest_move` (highest power × effectiveness, never switches by choice, after a faint the next
Pokémon in order) and `smart_switcher` (strongest move; after a faint, the team member with the best
matchup; switches by choice when the active Pokémon can barely hurt the enemy and a healthy team
member has a much better matchup).

### The 3v3 agent (`agent/team_train.py`, `agent/team_network.py`)

Same REINFORCE recipe as the tuned 1v1 agent (per-turn HP reward, returns, baseline, keep the best
network), with three changes:

1. **Team HP in the reward:** the per-turn reward is the enemy *team's* HP lost minus your team's HP
   lost, so switching doesn't look like a sudden HP gain or loss.
2. **Discounting (γ = 0.7):** battles are long, so each later reward counts 0.7× less per step and an
   action is judged mostly by the next few turns. This alone took the plain network from ~56% to ~62%.
3. **Action-scoring network:** instead of one output per action slot, one small shared network
   (64 + 10 inputs → 64 ReLU → 1 score) scores every action from the state plus that action's own
   numbers, then a softmax over the legal actions. What it learns about one move slot applies to all
   of them. The 1v1-style network (`--net plain`, 64 → 64 → 7) is kept for comparison.

```bash
python -m agent.team_train              # ~10 minutes, 100,000 battles, saves team_policy.npz
python -m agent.team_train --net plain  # the 1v1-style network
python -m agent.team_evaluate           # win rate, draws and switches vs the 3 baselines
```

### Watch a 3v3 battle

`python -m agent.play_3v3` plays one battle on the test routes and prints it turn by turn: both
teams' HP (`*` marks the Pokémon out), the action your side picked, the move the opponent used,
forced switches, and the result.

```bash
python -m agent.play_3v3                       # the trained network (team_policy.npz), seed 0
python -m agent.play_3v3 --seed 3              # another battle
python -m agent.play_3v3 --player smart        # watch a baseline: random, strongest or smart
python -m agent.play_3v3 --model my.npz --split train --battles 3
```

The same `--seed` gives every player the same teams, so you can watch the network and a baseline
handle the very same battle. `team_policy.npz` isn't in the repository; make it with
`python -m agent.team_train`.

```
turn 7 (forced switch): [*SANDSHREW 0/30, ABRA 32/32, ABRA 44/44] vs [WEEDLE 0/24, *SPEAROW 31/41, RATTATA 37/37]
  your Pokémon fainted -> you switch to ABRA
turn 7: [SANDSHREW 0/30, ABRA 32/32, *ABRA 44/44] vs [WEEDLE 0/24, *SPEAROW 31/41, RATTATA 37/37]
  you use TELEPORT, foe SPEAROW uses GROWL
```

### 3v3 results

Win rate on 5,000 test-route battles (routes never seen in training), every player facing exactly
the same teams. With 5,000 battles a win rate is accurate to about ±1.3 points.

| Player | Test routes | Train routes | Switches by choice per battle |
|---|---|---|---|
| Random legal action | 32.7% | 38.6% | 8.6 |
| Strongest move (never switches) | 66.7% | 57.6% | 0 |
| Smart switcher (heuristic) | 65.2% | 59.4% | 0.37 |
| Plain network (64 → 64 → 7), 3 training seeds | 61.2–61.7% | 56.1% | 0.65–0.87 |
| **Action-scoring network**, 3 training seeds | **66.4–66.9%** | 57.9% | 0 |

In plain words: the trained agent wins about two battles in three against teams from routes it never
trained on (random play wins one in three), level with the hand-written "strongest move" rule (the difference is inside the noise). It learned to stop switching by choice
altogether, and when its Pokémon faints it picks the replacement the matchup heuristic would pick
92% of the time (versus 70% for "next in order"). Its moves match the strongest-move rule 95% of the
time. Switching by choice didn't pay off for the heuristic either (65.2% vs 66.7%): in Gen 1 a switch
hands the opponent a free hit, and with only type information to go on that rarely gets repaid.
The best network is picked by its test win rate during training (as in the 1v1 agent); the table
uses a different set of test battles, but treat the top row as slightly optimistic.

## Gen 1 battle simulator (`environment/sim/`)

A Python re-implementation of Pokémon Red/Blue battles, so the agent can train without a ROM.
All data is generated from [pret/pokered](https://github.com/pret/pokered):

- 151 species: base stats, types, level-up learnsets (`environment/sim_data.py`, from `environment/tools/gen_sim_data.py`)
- 165 moves with power, type, accuracy, PP and effect, plus the Gen 1 type chart (`environment/gen1_data.py`, from `environment/tools/gen_data.py`)
- Wild encounter tables for 55 maps and 391 trainer parties

Mechanics (`environment/sim/mechanics.py`): the Gen 1 stat formula with DVs, the damage formula
(random 217–255, 997 cap, >255 stat scaling), STAB, dual-type effectiveness, the
physical/special split by type, crits from base Speed (high-crit moves ×8, crits ignore stat
stages), the Gen 1 stage table, accuracy with the 1/256 miss, sleep/freeze/paralysis/burn/poison/
Toxic/confusion/flinch, side-effect chances and type immunities, multi-hit, recoil, drain, OHKO,
fixed-damage moves, Recover/Rest, Reflect/Light Screen, Hyper Beam recharge, two-turn moves,
Leech Seed, Explosion, Haze, Quick Attack priority and Struggle. A few rare moves are simplified;
the module docstring lists them.

Matchups (`environment/sim/scenarios.py`): random wild or trainer opponents up to a level cap, with
movesets built by the game's own rule (last four moves learned). Your side is 1–3 Pokémon at a
similar level. Wild opponents pick moves at random, trainers use the game's AI modifiers. A
`train`/`test` split holds out Routes 8, 9, 24, 25 and the Lass, Hiker, Brock, Misty and Rocket
classes so generalization can be measured.

```python
import random
from environment.sim.mechanics import Battle
from environment.sim.scenarios import ScenarioPool, enemy_choice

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
python environment/scripts/sim_battle.py          # play a simulated battle in the terminal
python environment/scripts/sim_battle.py --auto   # watch a random one
```

## Real game interface (for the final demo)

The real game runs in [NousResearch/pokemon-agent](https://github.com/NousResearch/pokemon-agent)'s
headless PyBoy emulator. You need your own Pokémon Red ROM (`red.gb`, English). It is not
included and must never be committed.

| File | What it does |
|---|---|
| `environment/ram.py` | Reads the battle state from RAM (`wBattleMon` / `wEnemyMon`, stat stages, party HP) |
| `environment/driver.py` | Turns "use move N" into button presses and runs the game to the next decision |
| `environment/emulator.py` | Creates the emulator, fast frame stepping |
| `environment/scripts/play.py` | Play in a window; closing it saves a state |
| `environment/scripts/capture_battles.py` | Builds battle-start states from a state standing in grass or facing a trainer |
| `environment/scripts/inspect_state.py` | Prints the battle state read from a save state |

Making battle states:

1. `python environment/scripts/play.py --rom red.gb --out states/start/route1_grass.state`: arrows move,
   `A` is A, `S` is B, `Enter` is Start, hold `Space` to fast-forward. In OPTION set TEXT SPEED
   FAST and BATTLE ANIMATION OFF. Walk into tall grass and close the window.
2. `python environment/scripts/capture_battles.py --rom red.gb --start states/start/route1_grass.state --out states/battles --prefix route1 --count 50`
3. `python environment/scripts/inspect_state.py --rom red.gb --state states/battles/route1_000.state`

The emulator driver hasn't been run on the real ROM yet, so expect to fix it before the demo.

## Schedule (due Tue Dec 15)

| Day | Goal |
|---|---|
| Tue Dec 8 | Simulator, simple 1v1 environment, real-game interface ✅ |
| Wed Dec 9 | Run the simple env; write the network (46 → 64 → 4) in NumPy ✅ |
| Thu Dec 10 | Write the REINFORCE training loop; first training run |
| Fri Dec 11 | Compare against the baselines; plot win rate during training |
| Sat Dec 12 | Tune learning rate / reward / network size; check the test routes |
| Sun Dec 13 | ROM demo: battle states, run the agent in the real game |
| Mon Dec 14 | Write-up and demo video |
| Tue Dec 15 | Buffer, submit |
